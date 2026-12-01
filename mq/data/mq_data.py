"""
Author: Lynn Ye
Created on: 2026/3/11
Brief: dataset for BeatPhase training
"""
import os
import pickle
import random
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch.utils.data.dataset import Dataset
from tqdm import tqdm

from mq.config import RD_SEED, MAX_PIANO_PITCH, MIN_PIANO_PITCH, OUT_DIR
from mq.data.data_augmentation import BPDataAugmentation
from mq.data_prep.lstm.beat_feature_extraction import get_beat_label

random.seed(RD_SEED)
torch.random.manual_seed(RD_SEED)


class BaseDataset(Dataset, ABC):
    def __init__(self, feature_folder, split, win_len, test_full):
        assert split in ['train', 'validation', 'test']
        assert os.path.exists(f'{feature_folder}/{split}.pkl')
        self.data = pickle.load(open(f'{feature_folder}/{split}.pkl', 'rb'))
        self.data_aug = None
        self.test_full = test_full  # Whether to input the whole score to the model, generate the entire performance
        # If not, just randomly sample like train
        self.split = split
        self.pad_id = 88
        # Fallback to default setting for score feature if model type not provided
        self.win_len = win_len

    @abstractmethod
    def prepare_feature(self, idx_item, start_idx, end_idx):
        """
        Given a randomly sampled window, tokenize / extract feature from MIDI seq (for both score and tap)
        :param idx_item:
        :param start_idx:
        :param end_idx:
        :return:
        """

        raise NotImplementedError

    def _sample_window(self, idx):
        feat, annotation = self.data[idx]
        if np.max(feat[:, 0]) > MAX_PIANO_PITCH + 1 or np.min(feat[:, 0]) < MIN_PIANO_PITCH:
            raise Exception("note range exceeds 88 keys")

        # Randomly sample a segment that is at most max_length long
        if self.split == 'train' or (self.split == 'test' and not self.test_full):
            start_idx = random.randint(0, max(0, len(feat) - 1 - self.win_len))
            end_idx = start_idx + self.win_len
            end_idx = min(len(feat), end_idx)
        elif self.split == 'validation':  # Always evaluate from the beginning, with window size
            start_idx, end_idx = 0, min(len(feat), self.win_len)
        elif self.split == 'test' and self.test_full:  # Evaluate on the entire sequence
            start_idx, end_idx = 0, len(feat)
        else:
            raise ValueError("Unknown split type")

        return int(start_idx), int(end_idx)

    def __len__(self):
        return len(self.data)


class BeatDataset(BaseDataset):
    """
    Convert beat phase dataset to binary beat classification dataset
    """

    def __init__(self, feature_folder, split, test_full=False, win_len=128,
                 downbeat_hint_prob=0.15, use_dbt_hint_prob=0.3, tempo_change_prob=1.0, pitch_shift_prob=1.0,
                 drop_note_prob=0.3):
        super().__init__(feature_folder=feature_folder, split=split, win_len=win_len, test_full=test_full)
        self.data_aug = BPDataAugmentation(tempo_change_prob=tempo_change_prob, pitch_shift_prob=pitch_shift_prob,
                                           drop_note_prob=drop_note_prob)
        self.downbeat_hint_prob = downbeat_hint_prob
        self.use_dbt_hint_prob = use_dbt_hint_prob

    def __getitem__(self, idx):
        start_idx, end_idx = self._sample_window(idx)

        feat, label = self.prepare_feature(idx, start_idx, end_idx)  # Prepare preliminary feature info
        if self.split == 'train':
            feat, label = self.data_aug(feat, label)  # Augmentation only for training data
        feat, label = self.clean_up_feature(feat, label)  # Final processing - convert to one hot, pad, etc.
        return feat, label

    def debug_item(self, idx, force_start, force_end):
        feat, label = self.prepare_feature(idx, force_start, force_end)  # Prepare preliminary feature info
        if self.split == 'train':
            feat, label = self.data_aug(feat, label)  # Augmentation only for training data
        feat, label = self.clean_up_feature(feat, label)  # Final processing - convert to one hot, pad, etc.
        return feat, label

    def prepare_feature(self, idx_item, start_idx, end_idx):
        feat, label = self.data[idx_item]
        feat = feat.copy()

        if isinstance(label, dict):
            # Assume ACPAS dataset with dict annotation
            label = get_beat_label(feat, label)
            # Concat downbeat guidance to feat
            feat = np.concatenate([feat, label[:, -1].reshape(-1, 1)], axis=1)
        assert feat.shape[-1] == 5

        return feat[start_idx: end_idx, :], label[start_idx: end_idx]

    def clean_up_feature(self, feat, label):
        """
        Returns features shifted for autoregressive modeling:
        Predicting b_t given features at t and ground truth labels at t-1.
        """
        # 1. Prepare base copies
        # feat: [pitch, onset, duration, velocity, dbt_guidance_raw]
        # label: [beat_gt, downbeat_gt]
        perf_feat = np.array(feat, copy=True, order='C')
        label = np.array(label, copy=True)
        num_notes = perf_feat.shape[0]

        # ==================================================
        # 2. GENERATE DECAYING HINT (on the raw timeline)
        # ==================================================
        onsets = feat[:, 1]
        hint_col = feat[:, -1]
        new_hints = np.zeros_like(hint_col, dtype=float)

        if self.split == 'train' and random.random() < self.use_dbt_hint_prob:
            diff = np.diff(hint_col, prepend=0, append=0)
            chunk_starts = np.where(diff == 1)[0]
            chunk_ends = np.where(diff == -1)[0] - 1

            keep_mask = np.random.rand(len(chunk_starts)) < self.downbeat_hint_prob
            kept_starts = chunk_starts[keep_mask]
            kept_ends = chunk_ends[keep_mask]

            if len(kept_starts) > 0:
                for s, e in zip(kept_starts, kept_ends):
                    new_hints[s: e + 1] = 1.0

                t_end_onsets = onsets[kept_ends][:, np.newaxis]
                delta_t = onsets - t_end_onsets
                decay_values = 1.0 - (delta_t / 2.0)
                decay_values = np.where((delta_t > 0) & (delta_t <= 2.0), decay_values, 0)

                if decay_values.size > 0:
                    combined_decay = np.max(decay_values, axis=0)
                    new_hints = np.maximum(new_hints, combined_decay)

        # ==================================================
        # 3. SHIFTING LOGIC (Teacher Forcing / Autoregressive)
        # ==================================================
        # We want features at index i to contain labels/hints from index i-1
        prev_beat = np.zeros(num_notes)
        prev_dbt = np.zeros(num_notes)
        prev_hint = np.zeros(num_notes)

        if num_notes > 1:
            prev_beat[1:] = label[:-1, 0]  # beat gt of previous note
            prev_dbt[1:] = label[:-1, 1]  # downbeat gt of previous note
            prev_hint[1:] = new_hints[:-1]  # shifted decay hint

        # ==================================================
        # 4. BASIC FEATURE TRANSFORMATIONS
        # ==================================================
        perf_feat[:, 0] -= MIN_PIANO_PITCH

        # Calculate IOI from onsets
        ioi = np.zeros(num_notes)
        ioi[1:] = perf_feat[1:, 1] - perf_feat[:-1, 1]
        perf_feat[:, 1] = ioi

        # Log transform IOI and Duration
        perf_feat[:, 1:3] = np.log1p(perf_feat[:, 1:3])

        # Log IOI Ratio
        log_ioi = perf_feat[:, 1]
        log_ioi_ratio = np.zeros_like(log_ioi)
        log_ioi_ratio[1:] = log_ioi[1:] - log_ioi[:-1]

        # ==================================================
        # 5. CONSOLIDATE FINAL FEATURE VECTOR
        # ==================================================
        # Current order: [pitch, ioi, dur, vel, prev_b, prev_db, prev_hint, log_ioi_ratio]
        final_feat = np.stack([
            perf_feat[:, 0],  # pitch
            perf_feat[:, 1],  # log ioi
            perf_feat[:, 2],  # log dur
            perf_feat[:, 3],  # velocity
            prev_beat,  # Teacher forcing: prev beat
            prev_dbt,  # Teacher forcing: prev downbeat
            prev_hint,  # Shifted guidance hint
            log_ioi_ratio  # log ioi ratio
        ], axis=1)

        # ==================================================
        # 6. LEFT PAD
        # ==================================================
        pad_len = self.win_len - num_notes
        if pad_len > 0:
            # Pitch pad is 88, all others 0
            perf_pad = np.zeros((pad_len, 8))
            perf_pad[:, 0] = 88
            final_feat = np.vstack([perf_pad, final_feat])

            label_pad = np.zeros((pad_len, 2))
            label = np.concatenate([label_pad, label])

        return torch.tensor(final_feat, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


class BPDataset(BaseDataset):
    """
    Beat phase dataset with multilevel or quantized level phase encoding for LSTM model.
    Multlevel:
    Level 1: tactus (predefined # for each time signature)
    Level 2: tatum (beat subdivision = 24 per tactus)

    Quantlevel:
    Label[0]: tatum (288 = 12 * 24)
    Label[1]: beat
    """

    def __init__(self, feature_folder, split, win_len=128, test_full=False,
                 downbeat_hint_prob=0.15, use_dbt_hint_prob=0.15, tempo_change_prob=1.0, pitch_shift_prob=1.0,
                 drop_note_prob=0.3):
        super().__init__(feature_folder=feature_folder, split=split, win_len=win_len, test_full=test_full)
        self.data_aug = BPDataAugmentation(tempo_change_prob=tempo_change_prob, pitch_shift_prob=pitch_shift_prob,
                                           drop_note_prob=drop_note_prob)
        self.downbeat_hint_prob = downbeat_hint_prob
        self.use_dbt_hint_prob = use_dbt_hint_prob

    def __getitem__(self, idx):
        start_idx, end_idx = self._sample_window(idx)

        feat, label = self.prepare_feature(idx, start_idx, end_idx)  # Prepare preliminary feature info
        if self.split == 'train':
            feat, label = self.data_aug(feat, label)  # Augmentation only for training data
        feat, label = self.clean_up_feature(feat, label)  # Final processing - convert to one hot, pad, etc.
        return feat, label

    def debug_item(self, idx, force_start, force_end):
        feat, label = self.prepare_feature(idx, force_start, force_end)  # Prepare preliminary feature info
        if self.split == 'train':
            feat, label = self.data_aug(feat, label)  # Augmentation only for training data
        feat, label = self.clean_up_feature(feat, label)  # Final processing - convert to one hot, pad, etc.
        return feat, label

    def prepare_feature(self, idx_item, start_idx, end_idx):
        feat, label = self.data[idx_item]
        feat = feat.copy()

        if self.split == 'train' and random.random() < self.use_dbt_hint_prob:
            # Randomly mask beat guidance
            hint_mask = feat[..., -1] == 1
            rand_mask = np.random.rand(hint_mask.sum()) < self.downbeat_hint_prob
            feat[..., -1][hint_mask] = rand_mask.astype(float)
        else:
            feat[..., -1] = 0

        return feat[start_idx: end_idx, :], label[start_idx: end_idx]

    def clean_up_feature(self, feat, label):
        """
        In case you need some final operations before returning the feats / labels
        - for example, you might want to do data augmentation in time space, then transform to log1p
        - convert pitch to one-hot index
        :param feat:
        :param label:
        :return:
        """
        perf_feat = np.array(feat, copy=True, order='C')
        label = np.array(label, copy=True)
        if len(label.shape) == 1:
            label = label.reshape(-1, 1)

        perf_feat[:, 0] -= MIN_PIANO_PITCH

        # Obtain log1p time encoding
        perf_feat[1:, 1] = perf_feat[1:, 1] - perf_feat[:-1, 1]
        perf_feat[0, 1] = 0
        perf_feat[:, 1:3] = np.log1p(perf_feat[:, 1:3])

        # ==================================================
        # LEFT PAD PERF
        # ==================================================
        perf_pad_len = self.win_len - perf_feat.shape[0]
        if perf_pad_len > 0:
            perf_pad = np.tile([88, 0, 0, 0, 0], (perf_pad_len, 1))
            perf_feat = np.vstack([perf_pad, perf_feat])

            label_pad = np.full((perf_pad_len, label.shape[-1]), 0)  # dummy value, ignored in loss calculation
            label = np.concatenate([label_pad, label])

        perf_tensor = torch.tensor(perf_feat, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return perf_tensor, label_tensor


def check_data():
    # data = BPDataset(feature_folder=OUT_DIR + '/bp-data/multilevelbp', split='train')
    # data = BeatDataset(feature_folder=OUT_DIR + '/bp-data/bpbeat', model_type='multbilsm', split='train')
    # data = BeatDataset(feature_folder=OUT_DIR + '/asap-based/mbt', split='train')
    # data = BPDataset(feature_folder=OUT_DIR + '/bp-acpas/quanbp', split='train')
    # data = BPDataset(feature_folder=OUT_DIR + '/bp-acpas/multbp', split='train')

    data = BeatDataset(feature_folder=OUT_DIR + '/beat-acpas/onlinembt', split='test',
                       win_len=512)
    for i in tqdm(range(len(data))):
        feat, label = data[i]
        # feat, label = data.debug_item(i, 0, 128)
        pass


def main():
    check_data()


if __name__ == "__main__":
    main()
