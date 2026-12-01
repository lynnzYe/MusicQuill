"""
Author: Lynn Ye
Created on: 2026/3/15
Brief: 
"""
import random
from abc import ABC, abstractmethod

import numpy as np

from mq.config import RD_SEED, MAX_PIANO_PITCH, MIN_PIANO_PITCH
from mq.data_prep.lstm.bp_rules import PLS_KEY_IDX, PLS_METER_IDX
from mq.util.logger import cllog
from mq.util.midi import pitch_shift_to_key_change

random.seed(RD_SEED)
np.random.seed(RD_SEED)


class BaseDataAugmentation(ABC):
    def __init__(self):
        pass

    def __call__(self, feature, annotations):
        return self.data_aug(feature, annotations)

    @abstractmethod
    def data_aug(self, feature, annotations):
        raise NotImplementedError


class BPDataAugmentation(BaseDataAugmentation):
    def __init__(self, tempo_change_prob=.5, tempo_change_range=(0.8, 1.2), pitch_shift_prob=1.0,
                 pitch_shift_range=(-12, 12), drop_note_prob=0.30, onset_jitter_prob=0.8):
        super().__init__()
        self.tempo_change_prob = tempo_change_prob
        self.tempo_change_range = tempo_change_range
        self.pitch_shift_prob = pitch_shift_prob
        self.pitch_shift_range = pitch_shift_range
        self.drop_note_prob = drop_note_prob
        self.onset_jitter_prob = onset_jitter_prob

    def data_aug(self, feature: np.ndarray, annotations: np.ndarray):
        feat, annot = feature.copy(), annotations.copy()
        # Perform various augmentation strategies
        feat, annot = self.tempo_change(feat, annot)
        feat, annot = self.pitch_shift(feat, annot)
        feat, annot = self.drop_note(feat, annot)
        feat, annot = self.onset_jitter(feat, annot)

        return feat, annot

    def tempo_change(self, feature, annotations):
        """
        Shift performance feat's time in milliseconds domain (assume not log1p)
        Score kept as it was (score fixed)
        :param feature:
        :param annotations:
        :return:
        """
        if random.random() > self.tempo_change_prob:
            return feature, annotations
        tempo_change_ratio = random.uniform(*self.tempo_change_range)

        feature[:, 1:3] *= 1 / tempo_change_ratio  # permute onset, duration only
        return feature, annotations

    def pitch_shift(self, feature, annotations):
        """
        Pitch shift on both score, performance, and label
        :param feature:
        :param annotations:
        :return:
        """
        if random.random() > self.pitch_shift_prob:
            return feature, annotations

        max_down = MIN_PIANO_PITCH - feature[:, 0].min().item()  # negative number
        max_up = MAX_PIANO_PITCH - feature[:, 0].max().item()  # positive number

        # Clamp within allowed shift range
        lower = max(self.pitch_shift_range[0], max_down)
        upper = min(self.pitch_shift_range[1], max_up)
        shift = np.random.randint(lower, upper + 1)

        feature[:, 0] += shift

        return feature, annotations

    def drop_note(self, feature, annotations):
        """
        Simulate user skipping behaviors by very occasionally dropping some random notes.
        - This logic should be mainly implemented at feature extraction stage - requires score mapping and heuristics
        - With score mapping, can compute note salience (importance) from beat, chord, voice, melody, etc.
            see RhythmicMatcher for a preliminary implementation.

        This function will just randomly drop some notes with low probability (trimmed input)
        :param feature:
        :param annotations:
        :return:
        """
        if random.random() < 0.5:  # 50% chance to consider dropping some notes
            return feature, annotations

        if len(feature) == 0:
            return feature, annotations

        # --- Vectorized note dropout ---
        keep_mask = np.array(np.random.rand(len(feature)) >= self.drop_note_prob)
        if keep_mask.all():
            return feature, annotations

        # --- Apply mask in-place ---
        new_perf_seq = feature[keep_mask]  # perf seq is already updated in place.
        new_annot = annotations[keep_mask]

        return new_perf_seq, new_annot

    def onset_jitter(self, feature, annotations):
        """
        Dynamic jitter: Standard deviation scales with the interval size.
        Short intervals = tight jitter. Long intervals = loose jitter.
        """
        if random.random() > self.onset_jitter_prob:  # 1-onset_jitter_prob to keep the original performance
            return feature, annotations

        onsets = feature[:, 1]
        intervals = np.diff(onsets, prepend=onsets[0])

        # Scaling factor 'k'.
        k = 0.02  # Choice of k: see plot_jitter_scaling
        dynamic_sigma = k * np.sqrt(np.maximum(intervals, 0.01))

        # Generate jitter based on the dynamic sigma for each note
        jitter = np.random.normal(0, dynamic_sigma)

        # Apply jitter
        feature[:, 1] = np.maximum(0, feature[:, 1] + jitter)

        # Re-sort to maintain temporal consistency
        sort_idx = np.argsort(feature[:, 1], kind='stable')
        feature = feature[sort_idx]
        annotations = annotations[sort_idx]

        return feature, annotations

    def hand_drop(self, feature, annotations):
        """
        may consider dropping left or right, to handle monophonic melody line onset quantization
        - require hand label for input performance
        - ACPAS, nASAP - new dataset, new perf feature to consider, saved for later
        TODO @Bmois
        """
        raise NotImplementedError


class BpPlusDataAugmentation(BPDataAugmentation):
    def __init__(self, tempo_change_prob=.5, tempo_change_range=(0.8, 1.2), pitch_shift_prob=1.0,
                 pitch_shift_range=(-12, 12), drop_note_prob=0.30, onset_jitter_prob=0.8):
        super().__init__()
        self.tempo_change_prob = tempo_change_prob
        self.tempo_change_range = tempo_change_range
        self.pitch_shift_prob = pitch_shift_prob
        self.pitch_shift_range = pitch_shift_range
        self.drop_note_prob = drop_note_prob
        self.onset_jitter_prob = onset_jitter_prob

    def pitch_shift(self, feature, annotations):
        """
        Handles key change brought by pitch shift.
        :param feature:
        :param annotations:
        :return:
        """
        if random.random() > self.pitch_shift_prob:
            return feature, annotations

        max_down = MIN_PIANO_PITCH - feature[:, 0].min().item()  # negative number
        max_up = MAX_PIANO_PITCH - feature[:, 0].max().item()  # positive number

        # Clamp within allowed shift range
        lower = max(self.pitch_shift_range[0], max_down)
        upper = min(self.pitch_shift_range[1], max_up)
        shift = np.random.randint(lower, upper + 1)

        if shift == 0:
            return feature, annotations
        feature[:, 0] += shift

        # handle key change
        old_keys = annotations[:, PLS_KEY_IDX]
        new_keys = pitch_shift_to_key_change(old_keys, shift)

        annotations[:, PLS_KEY_IDX] = new_keys
        return feature, annotations

    def drop_note(self, feature, annotations):
        if random.random() < 0.5 or len(feature) == 0:
            return feature, annotations

        keep_mask = np.random.rand(len(feature)) >= self.drop_note_prob
        if keep_mask.all():
            return feature, annotations

        # 1. Capture the meters that are about to be deleted
        # Get indices of notes that have a meter AND are being dropped
        dropped_meter_mask = (annotations[:, PLS_METER_IDX] != 9) & (~keep_mask)
        dropped_meters = annotations[dropped_meter_mask, PLS_METER_IDX]

        # 2. Find where those dropped meters should go
        # For every dropped meter index, we need the first True in keep_mask that comes after it
        dropped_indices = np.where(dropped_meter_mask)[0]

        # Create the new filtered arrays
        new_perf_seq = feature[keep_mask]
        new_annot = annotations[keep_mask]

        # Calculate the new indices in the 'kept' array
        # np.cumsum(keep_mask) gives the count of kept notes up to each point
        # Subtract 1 to get the 0-based index in the new pruned array
        new_indices = np.cumsum(keep_mask)

        for old_idx, meter_val in zip(dropped_indices, dropped_meters):
            # The index of the "next surviving note" in the new array
            # is just the cumsum value at the old_idx
            target_new_idx = new_indices[old_idx]

            # If the target is within the bounds of the new array, assign it
            if target_new_idx < len(new_annot):
                new_annot[target_new_idx, PLS_METER_IDX] = meter_val

        return new_perf_seq, new_annot


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
