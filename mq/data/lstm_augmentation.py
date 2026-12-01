"""Exact augmentation policy used for the published MidiBeatSS model."""
import random

import numpy as np

from mq.config import RD_SEED, MAX_PIANO_PITCH, MIN_PIANO_PITCH

random.seed(RD_SEED)
np.random.seed(RD_SEED)


class DataAugmentation:
    def __init__(self, tempo_change_prob=1.0, tempo_change_range=(0.8, 1.2),
                 pitch_shift_prob=1.0, pitch_shift_range=(-12, 12),
                 extra_note_prob=0.5, missing_note_prob=0.5, feature='beat'):
        self.tempo_change_prob = tempo_change_prob
        self.tempo_change_range = tempo_change_range
        self.pitch_shift_prob = pitch_shift_prob
        self.pitch_shift_range = pitch_shift_range
        self.extra_note_prob = extra_note_prob
        self.missing_note_prob = missing_note_prob
        self.feature = feature

    def __call__(self, notes, annotations):
        if random.random() < self.tempo_change_prob:
            ratio = random.uniform(*self.tempo_change_range)
            notes[:, 1:3] *= 1 / ratio
            annotations['beats'] *= 1 / ratio
            annotations['downbeats'] *= 1 / ratio
        if random.random() < self.pitch_shift_prob:
            pitches = notes[:, 0]
            lower = max(self.pitch_shift_range[0], MIN_PIANO_PITCH - pitches.min().item())
            upper = min(self.pitch_shift_range[1], MAX_PIANO_PITCH - pitches.max().item())
            notes[:, 0] += np.random.randint(lower, upper + 1)
        choice = random.random()
        if choice < self.extra_note_prob:
            doubled = np.zeros((len(notes) * 2, 4))
            doubled[::2] = notes
            doubled[1::2] = notes
            shift = ((np.round(np.random.random(len(doubled))) - 0.5) * 24).astype(int)
            shift[::2] = 0
            doubled[:, 0] += shift
            doubled[:, 0][doubled[:, 0] < MIN_PIANO_PITCH] += 12
            doubled[:, 0][doubled[:, 0] > MAX_PIANO_PITCH] -= 12
            ratio = random.random() * 0.3
            probabilities = np.random.random(len(doubled))
            probabilities[::2] = 0
            notes = doubled[probabilities < ratio]
        elif choice > 1 - self.missing_note_prob:
            candidates = np.diff(notes[:, 1]) < 0.07
            probabilities = candidates * np.random.random(len(candidates))
            notes = notes[np.concatenate([[True], probabilities < 1 - random.random()])]
        return notes, annotations
