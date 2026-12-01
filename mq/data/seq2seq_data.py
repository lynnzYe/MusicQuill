"""
Author: Lynn Ye
Created on: 2026/3/26
Brief: 
"""
import random

import numpy as np
import torch
from tqdm import tqdm

from mq.config import OUT_DIR, MAX_PIANO_PITCH, MIN_PIANO_PITCH, RD_SEED
from mq.data.data_augmentation import BPDataAugmentation
from mq.data.mq_data import BPDataset
from mq.data.multbp_tokenizer import MultBPTokenizer

MIN_CONTEXT_NOTE = 14  # 1 1 5 5 | 6 6 5 - | 4 4 3 3 | 2 2 1 -
MIN_TIME_WINDOW = 3.0  # minimum 3 second for context information


class AbsMultBPTokenDataset(BPDataset):
    """
    Building upon the multilevel beat phase dataset,
    it performs data augmentation on the fly, then tokenize to transformer input seq + label

    Assume absolute time encoding

    Encoder input: [tuple_0, tuple_1, ...] length = n_notes
        - where tuple_0 = a selection of set from {pitch, abs time, dt, next dt, log ratio, velocity, duration, ...}
        - initial feature: [pitch, onset, velocity, duration]
        - output data: tuple(enc_tokens, dec_tokens)
            - enc_tokens: (n * k) [e.g. pitch_id, time_id, pitch, time, ...]
            - dec_tokens: (n * 2, ) [tactus, tatum, tactus, tatum ....]
    Decoder output: [tactus_0, tatum_0, tactus_1, tatum_1...] length = len(enc_input) * 2
    """

    def __init__(self, feature_folder, split, tokenizer_config_name, test_full=False,
                 tempo_change_prob=1.0, pitch_shift_prob=1.0, drop_note_prob=0.3, onset_jitter_prob=0.8):
        super().__init__(feature_folder=feature_folder, split=split, test_full=test_full)
        # assert self.split != 'test', "Under development"
        # assert 'abs' in tokenizer_config_name, 'this class assumes absolute time encoding'
        self.tokenizer = MultBPTokenizer(config_name=tokenizer_config_name)
        self.data_aug = BPDataAugmentation(tempo_change_prob=tempo_change_prob, pitch_shift_prob=pitch_shift_prob,
                                           drop_note_prob=drop_note_prob, onset_jitter_prob=onset_jitter_prob)
        self.return_raw_dec = self.tokenizer.config.get("ret_raw_label", False)

    def __getitem__(self, idx):
        start_idx, end_idx = self._sample_window(idx)

        feat, label = self.prepare_feature(idx, start_idx, end_idx)  # Prepare preliminary feature info
        if self.split == 'train':
            feat, label = self.data_aug(feat, label)  # Augmentation only for training data
        feat, label = self.clean_up_feature(feat, label)  # Final processing - convert to one hot, pad, etc.
        return feat, label

    def _sample_window(self, idx):
        if self.split == 'test':
            return 0, len(self.data[idx][0])
        feat, _ = self.data[idx]
        # Just grab the maximum possible number of notes we might need.
        # We may add a small buffer (e.g., +10) in case augmentation logic needs it,
        # but tokenizer.max_notes is usually enough. (mean final win note count: 114, for max time = 10)
        max_notes = self.tokenizer.max_notes

        if len(feat) <= max_notes:
            return 0, len(feat)

        start_idx = random.randint(0, len(feat) - max_notes)  # Last bit might not get sampled - similar to our usage
        end_idx = start_idx + max_notes

        return int(start_idx), int(end_idx)

    def debug_item(self, idx, force_start, force_end):
        feat, label = self.prepare_feature(idx, force_start, force_end)  # Prepare preliminary feature info
        if self.split == 'train':
            feat, label = self.data_aug(feat, label)  # Augmentation only for training data
        feat, label = self.clean_up_feature(feat, label)  # Final processing - convert to one hot, pad, etc.
        return feat, label

    def prepare_feature(self, idx_item, start_idx, end_idx):
        feat, label = self.data[idx_item]
        assert len(feat) == len(label)
        return feat[start_idx: end_idx, :], label[start_idx: end_idx]

    def clean_up_feature(self, feat, label):
        assert 'abs' in self.tokenizer.config_name, 'this is for absolute time enc. feature clean up'
        # 1. Enforce the time limit (10.0s) relative to the first note
        # This handles cases where tempo augmentation made the sequence too long.
        assert len(feat) > 0, 'at least one note...'
        relative_onsets = feat[:, 1] - feat[0, 1]
        time_mask = relative_onsets < self.tokenizer.config['max_time']
        # Truncate both to the last note that fits within the time window
        feat = feat[time_mask]
        label = label[time_mask]

        # 2. Randomly shorten the sequence further to support variable length training
        # This is where we decide the 'target_note_count' for this specific batch
        # if self.split == 'train':
        curr_max = len(feat)
        target_count = random.randint(min(MIN_CONTEXT_NOTE, curr_max), curr_max)
        feat = feat[:target_count]
        label = label[:target_count]

        # 3. Tokenize (this handles the offsets, BOS/EOS, and PAD to fixed max_length)
        perf_tokens = self.tokenizer.tokenize_encoder(feat)

        if not self.return_raw_dec:
            dec_ret = torch.tensor(self.tokenizer.tokenize_decoder(label), dtype=torch.long)
        else:
            # Pad label to match batch length
            if len(label) < self.tokenizer.max_notes:
                label = np.concatenate(
                    [label, np.full((self.tokenizer.max_notes - len(label), label.shape[-1]),
                                    self.tokenizer.token_offset_map['pad'])],
                    axis=0)
            dec_ret = torch.tensor(label, dtype=torch.long)

        return torch.tensor(perf_tokens, dtype=torch.long), dec_ret


class DtMultBPTokenDataset(AbsMultBPTokenDataset):
    """
    Similar to ABS dataset above, it performs data augmentation on the fly, then tokenize to transformer input seq + label

    Assume log1p time encoding with multiplier (mu-law)

    Encoder input: [tuple_0, tuple_1, ...] length = n_notes
       - initial feature: [pitch, onset, velocity, duration]
       - return: tuple(enc_tokens, dec_tokens)
           - enc_tokens: (n * k) [pitch_id, dt_id, pitch, dt ...]
           - dec_tokens: (n * 2, ) [tactus, tatum, tactus, tatum ....]
    """

    def __init__(self, feature_folder, split, tokenizer_config_name, test_full=False,
                 tempo_change_prob=1.0, pitch_shift_prob=1.0, drop_note_prob=0.3, onset_jitter_prob=0.8):
        super().__init__(feature_folder, split, tokenizer_config_name, test_full,
                         tempo_change_prob, pitch_shift_prob, drop_note_prob, onset_jitter_prob=onset_jitter_prob)

    def clean_up_feature(self, feat, label):
        assert 'delta' in self.tokenizer.config_name, 'this is for delta time enc. feature clean up'
        # 1. Basic check
        curr_max = len(feat)
        if curr_max == 0:
            return torch.zeros((self.tokenizer.max_enc_length,), dtype=torch.long), \
                torch.zeros((self.tokenizer.max_dec_length,), dtype=torch.long)
        # assert np.max(feat[:, 0]) <= MAX_PIANO_PITCH - MIN_PIANO_PITCH + 1
        # 2. Define the "Temporal Minimum" (e.g., 2.0 seconds)
        # This ensures we don't just get 8 notes of a trill in 100ms

        # Calculate relative time from the start of this window
        relative_onsets = feat[:, 1] - feat[0, 1]

        # Find the first index that satisfies the time requirement
        # np.searchsorted is efficient for this as onsets are sorted
        min_time_idx = np.searchsorted(relative_onsets, MIN_TIME_WINDOW)

        # 3. Randomize the length for variable-length training
        if self.split == 'train':
            # Lower bound is the HIGHER of (MIN_CONTEXT_NOTE) or (index that hits MIN_TIME_WINDOW)
            lower_bound = max(MIN_CONTEXT_NOTE, min_time_idx)

            if lower_bound < curr_max:
                target_count = random.randint(lower_bound, curr_max)
            else:
                target_count = curr_max

            feat = feat[:target_count]
            label = label[:target_count]

        # 4. Tokenize using dt tokenizer
        # (Note: DT logic doesn't care about absolute 10s limits,
        # just the token limit of the model)
        perf_tokens = torch.tensor(self.tokenizer.tokenize_encoder(feat), dtype=torch.long)
        dec_tokens = torch.tensor(self.tokenizer.tokenize_decoder(label), dtype=torch.long)
        # if __debug__:
        #     print(f"Max DT Token: {perf_tokens[1::2].max()}")  # Check if it exceeds vocab
        #     print(f"Any NaNs in feat: {torch.isnan(perf_tokens).any()}")
        #     print(f"Any Negatives in feat: {(perf_tokens < 0).any()}")

        return perf_tokens, dec_tokens


            # meter_indices = label['meter'] - 3
            # valid_mask = (meter_indices >= 0) & (meter_indices < 9)
            # valid_indices = meter_indices[valid_mask].numpy().astype(int)
            # if len(valid_indices) > 0:
            #     meter_counts += np.bincount(valid_indices, minlength=9)

            # ns = data.debug_get_item(i)
            # mid = note_seq_to_midi(ns[0])
            # mid.save("/Users/kurono/Desktop/mids.mid")
            # pass
    # for meter_idx, count in enumerate(meter_counts):
    #     print(f"Meter Index {meter_idx}: {count} occurrences")


if __name__ == "__main__":
    main()
    # sanity_check_plus_dataset()
