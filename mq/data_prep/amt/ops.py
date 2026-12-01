"""
Author: Lynn Ye
Created on: 2026/3/9
Brief: operations for AMT-style data creation
"""
import numpy as np

from mq.config import MIN_PIANO_PITCH, MAX_PIANO_PITCH


def pitch_augmentation(note_seq, n_pitch_shift=15):
    """
    :param note_seq: a single note seq object
    :param n_pitch_shift: 11 enough to cover all keys. Setting a higher number also handles register augmentation
    :return:
    """
    all_seqs = [note_seq]
    max_p = np.max(note_seq[:, 0])
    min_p = np.min(note_seq[:, 0])

    # Absolute limits for the entire sequence
    max_up = MAX_PIANO_PITCH - max_p
    max_down = MIN_PIANO_PITCH - min_p  # This will be negative (e.g., -20)

    # Calculate the window
    # Start with a centered window: [-5, +6] for n=11
    half = n_pitch_shift // 2
    low = -half
    high = n_pitch_shift - half

    # Slide the window if it hits the ceiling
    if high > max_up:
        shift_down = high - max_up
        low -= shift_down
        high -= shift_down

    # Slide the window if it hits the floor
    if low < max_down:
        shift_up = max_down - low
        low += shift_up
        high += shift_up

    # Final safety clamp: ensure we don't exceed actual physical limits
    actual_low = int(max(low, max_down))
    actual_high = int(min(high, max_up))

    # Apply Pitch Shifts
    for s in range(actual_low, actual_high + 1):
        if s == 0: continue
        aug_pitch = note_seq.copy()
        aug_pitch[:, 0] += s
        all_seqs.append(aug_pitch)

    return all_seqs


def get_split_stretch_factors(n_sample, stretch_range=(0.8, 1.2), threshold=0.05):
    # Determine how many samples to take from each side
    n_low = n_sample // 2
    n_high = n_sample - n_low

    # Sample from [min, 1.0 - threshold]
    low_samples = np.random.uniform(stretch_range[0], 1.0 - threshold, n_low)

    # Sample from [1.0 + threshold, max]
    high_samples = np.random.uniform(1.0 + threshold, stretch_range[1], n_high)

    return np.concatenate([low_samples, high_samples])


def stretch_augmentation(note_seq_list, stretch_range=(0.8, 1.2), n_sample=5):
    """
    Keep the original note_seq
    Additionally performs time stretch sampled uniformly from the range for n_sample times
    :param note_seq_list: list of note_seq arr
    :param stretch_range:
    :param n_sample:
    :return:
    """
    all_seqs = []
    for seq in note_seq_list:
        all_seqs.append(seq)  # keep the original performance
        stretch_factors = get_split_stretch_factors(stretch_range=stretch_range, n_sample=n_sample)
        for f in stretch_factors:
            if np.isclose(f, 1.0): continue
            aug_time = seq.copy()
            aug_time[:, 1] *= f  # Onset
            aug_time[:, 2] *= f  # Duration
            all_seqs.append(aug_time)
    return all_seqs


def augment_note_seq(note_seq, n_pitch_shift=15, stretch_range=(0.8, 1.2), n_stretch_sample=5):
    """
    Input annotated note seq, create augmented variants of the input note_seq by:
    1. pitch augmentation
    2. stretch
    3. monophony reduction / dropping (TODO..
    4. onset jitter (TODO..
    :param note_seq: [pitch, onset, duration, velocity]
    :param n_pitch_shift: center input pitch, perform [-n, +n-1] pitch shift where n + n-1 = n_pitch_shift
                            if not enough space, search in the other direction
    :param stretch_range: range of time stretch to be sampled uniformly
    :param n_stretch_sample: sample n different random time stretches
    """
    # 1. Pitch shift
    all_seqs = pitch_augmentation(note_seq, n_pitch_shift=n_pitch_shift)

    # 2. Time stretch
    all_seqs = stretch_augmentation(all_seqs, stretch_range=stretch_range, n_sample=n_stretch_sample)

    return all_seqs


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
