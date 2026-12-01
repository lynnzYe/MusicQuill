"""Dataset used to train the published MidiBeatSS beat/downbeat model."""
import copy
import pickle
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from mq.config import MAX_PIANO_PITCH, MIN_PIANO_PITCH
from mq.data.lstm_augmentation import DataAugmentation

TOLERANCE = 0.07


def get_beat_label(note_seq, annotation):
    note_times = note_seq[:, 1]

    def compute_flags(times, targets):
        flags = np.zeros(len(times), dtype=np.int8)
        indices = np.searchsorted(targets, times)
        for i, time in enumerate(times):
            candidates = []
            if indices[i] < len(targets):
                candidates.append(targets[indices[i]])
            if indices[i] > 0:
                candidates.append(targets[indices[i] - 1])
            if any(abs(time - candidate) <= TOLERANCE for candidate in candidates):
                flags[i] = 1
        return flags

    beats = compute_flags(note_times, annotation['beats'])
    downbeats = compute_flags(note_times, annotation['downbeats'])
    if not np.all(beats & downbeats == downbeats):
        raise ValueError('Beat and downbeat labels do not overlap.')
    return beats, downbeats


class LSTMBeatDataset(Dataset):
    def __init__(self, feature_folder, split, max_length=512, prefix='', **_):
        if split == 'validation':
            split = 'valid'
        assert split in ('train', 'valid', 'test')
        with open(f'{feature_folder}/{prefix}{split}.pkl', 'rb') as handle:
            self.data = pickle.load(handle)
        self.data_aug = DataAugmentation(feature='beat')
        self.split = split
        self.prefix = prefix
        self.max_length = max_length

    def use_entire_seq(self):
        return self.split == 'test' or (self.split == 'valid' and self.prefix != '')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = copy.deepcopy(self.data[idx])
        if self.split == 'train':
            sample = self.data_aug(*sample)
        notes, annotation = sample
        if np.max(notes[:, 0]) > MAX_PIANO_PITCH or np.min(notes[:, 0]) < MIN_PIANO_PITCH:
            raise ValueError('Note range exceeds the 88 piano keys.')

        if self.split == 'train':
            start = random.randint(0, max(0, len(notes) - 1))
            end = min(len(notes), start + self.max_length)
        elif self.split == 'valid' and self.prefix == '':
            start, end = 0, min(len(notes), self.max_length)
        else:
            start, end = 0, len(notes)

        notes = notes[start:end]
        for key in annotation:
            if key in ('onsets_musical', 'note_value', 'hands', 'hands_mask') and annotation[key] is not None:
                annotation[key] = annotation[key][start:end]

        sos = np.array([[MAX_PIANO_PITCH + 1, 0, 0, 0]])
        notes = np.concatenate([sos, notes], axis=0)
        if not self.use_entire_seq():
            notes = notes[:self.max_length]

        beat, downbeat = get_beat_label(notes, annotation)
        input_beat = np.concatenate([[0, 0], beat[1:-1]])
        input_downbeat = np.concatenate([[0, 0], downbeat[1:-1]])
        target_beat = np.concatenate([[0], beat[1:]])
        target_downbeat = np.concatenate([[0], downbeat[1:]])

        notes[:, 0] -= MIN_PIANO_PITCH
        notes[:, 1] = np.log1p(np.diff(np.concatenate([[0], notes[:, 1]])))
        features = np.concatenate([
            notes[:, [0, 1, 3]], input_beat[:, None], input_downbeat[:, None]
        ], axis=1)

        if not self.use_entire_seq() and len(features) < self.max_length:
            pad = self.max_length - len(features)
            padded = np.zeros((pad, 5))
            padded[:, 0] = 88
            features = np.concatenate([padded, features])
            target_beat = np.concatenate([np.zeros(pad), target_beat])
            target_downbeat = np.concatenate([np.zeros(pad), target_downbeat])

        result = (
            torch.tensor(features, dtype=torch.float32),
            (torch.tensor(target_beat, dtype=torch.float32),
             torch.tensor(target_downbeat, dtype=torch.float32)),
        )
        return result + (annotation,) if self.use_entire_seq() else result
