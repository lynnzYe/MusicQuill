"""
Author: Lynn Ye
Created on: 2026/3/16
Brief: 
"""

import pandas as pd
from tqdm import tqdm
import numpy as np
from mq.data_prep.lstm.beat_feature_extraction import asap_beat_extractor, beat_bp_extractor
from mq.data_prep.lstm.bp_feature_extraction import multilevel_bp_extraction
from mq.util.logger import cllog


def compare_asap_nasap_label(onset_tol=1e-3, dur_tol=1e-3):
    nasap_meta = pd.read_csv('/Users/kurono/Documents/code/mbt+/output/bp-data/metadata.csv')
    asap_meta = pd.read_csv("/Users/kurono/Documents/code/mbt+/output/asap-based/metadata.csv")

    beat_err_list = []
    downbeat_err_list = []
    rows = []
    for i, row in tqdm(nasap_meta.iterrows(), total=len(nasap_meta)):
        piece = row['folder']
        performer = row['performer']
        asap_row = asap_meta[
            (asap_meta['folder'] == piece) &
            (asap_meta['performer'] == performer)
            ]

        nasap_feat, nasap_label = beat_bp_extractor(row)
        if len(asap_row) == 0:
            cllog.warn("ASAP not found for:", piece, performer)
            continue
        asap_feat, asap_label = asap_beat_extractor(asap_row.iloc[0])

        pitch_n = nasap_feat[:, 0][:, None]
        onset_n = nasap_feat[:, 1][:, None]
        dur_n = nasap_feat[:, 2][:, None]
        vel_n = nasap_feat[:, 3][:, None]

        pitch_a = asap_feat[:, 0][None, :]
        onset_a = asap_feat[:, 1][None, :]
        dur_a = asap_feat[:, 2][None, :]
        vel_a = asap_feat[:, 3][None, :]

        # Step 1: build full match matrix (N_nasap x N_asap)
        onset_match = np.abs(onset_n - onset_a) < onset_tol
        pitch_match = pitch_n == pitch_a
        dur_match = np.abs(dur_n - dur_a) < dur_tol
        vel_match = vel_n == vel_a
        match_matrix = onset_match & pitch_match & dur_match & vel_match

        # Step 2: enforce one-to-one matching (greedy but vectorized-ish)
        matched_indices = -np.ones(len(nasap_feat), dtype=int)
        used = np.zeros(len(asap_feat), dtype=bool)
        for i in range(len(nasap_feat)):
            candidates = np.where(match_matrix[i] & ~used)[0]
            if len(candidates) > 0:
                j = candidates[0]  # take first available match
                matched_indices[i] = j
                used[j] = True

        asap_matched_label = asap_label[matched_indices, :]
        assert len(asap_matched_label) == len(nasap_label)

        beat_err = np.sum(asap_matched_label[:, 0] != nasap_label[:, 0]) / len(nasap_label)
        downbeat_err = np.sum(asap_matched_label[:, 1] != nasap_label[:, 1]) / len(nasap_label)
        beat_err_list.append(beat_err)
        downbeat_err_list.append(downbeat_err)
        rows.append(row)
    print("Result:")
    print("Beat/downbeat err mean: ", np.mean(beat_err_list), np.mean(downbeat_err_list))
    print("Beat/downbeat err max: ", np.max(beat_err_list), np.max(downbeat_err_list))
    indices = np.argsort(beat_err_list)
    print("Top 20 problematic data:")
    for i in reversed(indices[-20:]):
        print(rows[i]['midi_path'])


def stat_multbp_quantization_err(meta_path):
    meta = pd.read_csv(meta_path)
    all_stats = []
    for _, row in tqdm(meta.iterrows(), total=len(meta)):
        _, _, stats = multilevel_bp_extraction(row['midi_path'], row['annot_path'])
        all_stats.append(stats)
    ...


def main():
    compare_asap_nasap_label()


if __name__ == "__main__":
    main()
