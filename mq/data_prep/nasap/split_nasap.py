"""
Author: Lynn Ye
Created on: 2026/2/16
Brief: create train/val/test split for ASAP dataset
"""
import json
import logging
import os.path
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from mq.config import RD_SEED
from mq.util.logger import cllog


class NASAPSplitter:
    def __init__(self, nasap_metadata_csv, out_dir=None):
        """
        asap_metadata_csv: path to official ASAP metadata.csv
        """
        self.out_dir = out_dir
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)

        # Load official ASAP metadata
        self.nasap_metadata = pd.read_csv(nasap_metadata_csv)

        # We only need folder -> (composer, title)
        self.folder_to_meta = (
            self.nasap_metadata[["folder", "composer", "title"]]
            .drop_duplicates()
            .set_index("folder")
            .to_dict("index")
        )

        self.metadata = None

    def prepare_metadata(self, nasap_dict, split_ratio=(0.8, 0.1, 0.1)):
        """
        :param nasap_dict: dict.
         example:
            {
                "Mozart/Piano_Sonatas/12-3": {
                    "performers": {
                            "BLINOV01": {
                                "perf_path": str,
                                "annot_path": str
                            },
                            "..." : {...}
                    }
                }
            }
        :param split_ratio: tuple, fractions for train/val/test
        """
        np.random.seed(RD_SEED)

        # ========================
        # Flatten ASAP dictionary
        # ========================
        records = []

        for folder_key, piece_data in nasap_dict.items():

            if folder_key not in self.folder_to_meta:
                cllog.warn("Cannot find folder key:", folder_key, 'in official (n)ASAP metadata')
                continue  # skip anything not in official metadata

            composer = self.folder_to_meta[folder_key]["composer"]
            title = self.folder_to_meta[folder_key]["title"]

            for performer, perf_data in piece_data.get("performers", {}).items():
                records.append({
                    "folder": folder_key,
                    "composer": composer,
                    "piece_title": title,  # official title
                    "performer": performer,
                    "midi_path": perf_data.get("perf_path", ""),
                    "annot_path": perf_data.get("annot_path", ""),
                })

        metadata = pd.DataFrame(records)

        # ==========================================================
        # HARD CONSTRAINT:
        # Unique piece = (composer, piece_title)
        # Entire piece goes to exactly ONE split
        # ==========================================================

        piece_table = (
            metadata.groupby(["composer", "piece_title"])
            .size()
            .rename("n_performances")
            .reset_index()
            .sample(frac=1, random_state=RD_SEED)  # shuffle pieces
            .reset_index(drop=True)
        )

        total_performances = metadata.shape[0]
        target_perf = {
            "train": split_ratio[0] * total_performances,
            "validation": split_ratio[1] * total_performances,
            "test": split_ratio[2] * total_performances,
        }

        split_perf_counts = {"train": 0, "validation": 0, "test": 0}
        composer_split_counts = defaultdict(lambda: {"train": 0, "validation": 0, "test": 0})

        piece_to_split = {}

        # ==========================================================
        # GREEDY ASSIGNMENT
        # Soft constraint: balance composer distribution
        # ==========================================================

        for _, row in piece_table.iterrows():
            composer = row["composer"]
            title = row["piece_title"]
            n_perf = row["n_performances"]

            best_split = None
            best_score = float("inf")

            for split in ["train", "validation", "test"]:

                # Penalize overfilling total target
                size_penalty = max(0, (split_perf_counts[split] + n_perf) - target_perf[split])

                # Composer imbalance term
                composer_fraction = (composer_split_counts[composer][split] / max(1, split_perf_counts[split]))

                score = size_penalty * 10 + composer_fraction

                if score < best_score:
                    best_score = score
                    best_split = split

            piece_to_split[(composer, title)] = best_split
            split_perf_counts[best_split] += n_perf
            composer_split_counts[composer][best_split] += n_perf

        # ==========================================================
        # Assign split labels back to full metadata
        # ==========================================================

        metadata["split"] = metadata.apply(
            lambda r: piece_to_split[(r["composer"], r["piece_title"])],
            axis=1
        )

        metadata = metadata.sort_values(
            by=["split", "composer", "piece_title"]
        ).reset_index(drop=True)

        metadata["id"] = np.arange(len(metadata)).astype(str)

        self.metadata = metadata

        # ========================
        # Diagnostics
        # ========================
        # ---- Unique pieces ----
        piece_counts = metadata.groupby("split")["piece_title"].nunique()
        total_pieces = metadata[["composer", "piece_title"]].drop_duplicates().shape[0]
        piece_percent = 100 * piece_counts / total_pieces

        print("\nUnique pieces per split:")
        for split in piece_counts.index:
            print(f"{split:>6}: {piece_counts[split]:5d} "
                  f"({piece_percent[split]:6.2f}%)")

        # ---- Performances ----
        perf_counts = metadata["split"].value_counts()
        total_perfs = len(metadata)
        perf_percent = 100 * perf_counts / total_perfs

        print("\nPerformances per split:")
        for split in perf_counts.index:
            print(f"{split:>6}: {perf_counts[split]:5d} "
                  f"({perf_percent[split]:6.2f}%)")
        composer_stats = (
            metadata.groupby(["split", "composer"])
            .size()
            .rename("n_performances")
            .reset_index()
        )

        print("\nComposer distribution:")
        print(composer_stats)

        # ========================
        # Save
        # ========================
        if self.out_dir:
            save_path = Path(self.out_dir, "metadata.csv")
            metadata.to_csv(save_path, index=False)
            print(f"\nMetadata saved to {save_path}")

        return metadata


def annot_json_to_path_dict(
        annot_base_dir,
        nasap_dir,
        score_align_thres=0.8,
        perf_align_thres=0.8
):
    """
    Build path dict for nASAP performances, filtered by alignment thresholds.

    Returns:
        {
            "Composer/PieceFolder": {
                "performers": {
                    "PerformerID": {
                        "perf_path": "path/to/PerformerID.mid",
                        "align_path": "path/to/PerformerID.pkl"
                    }
                }
            }
        }
    """

    annot_base_dir = Path(annot_base_dir)
    nasap_dir = Path(nasap_dir)

    annot_json_path = annot_base_dir / "phase_data.json"
    assert os.path.exists(annot_json_path)

    with open(annot_json_path, "r") as f:
        annot_data = json.load(f)

    path_dict = {}

    total_align, valid_align = 0, 0
    for folder_key, performers in annot_data.items():
        piece_folder = nasap_dir / folder_key
        if not piece_folder.exists():
            cllog.warn("Cannot find piece folder:", piece_folder)
            continue

        for performer_id, rates in performers.items():
            perf_rate = rates[performer_id].get("perf_align_pct", 0)
            score_rate = rates[performer_id].get("score_align_pct", 0)
            total_align += 1
            # Skip those with low align rate
            if perf_rate < perf_align_thres or score_rate < score_align_thres:
                cllog.debug(f"Skipping: {folder_key}/{performer_id}, perf, score rate: {perf_rate} {score_rate}")
                continue

            # Annotation pkl path
            annot_pkl_path = annot_base_dir / folder_key / f"{performer_id}.pkl"
            if not annot_pkl_path.exists():
                cllog.warn("Cannot find align csv:", annot_pkl_path)
                continue

            # Try to find performance MIDI
            perf_midis = list(piece_folder.glob(f"{performer_id}*.mid"))
            if len(perf_midis) == 0:
                continue
            elif len(perf_midis) > 1:
                cllog.warn(f"More than two performances with id {performer_id} found")

            perf_midi_path = str(perf_midis[0])

            # Initialize piece entry if needed
            if folder_key not in path_dict:
                path_dict[folder_key] = {
                    "performers": {}
                }

            path_dict[folder_key]["performers"][performer_id] = {
                "perf_path": perf_midi_path,
                "annot_path": str(annot_pkl_path)
            }
            valid_align += 1

    cllog.info(f"Percent of valid perf annot pairs: {valid_align / total_align:.3f}")

    return path_dict


def write_nasap_split(annot_dir, nasap_dir, out_dir=None, split_ratio=(0.8, 0.1, 0.1)):
    """
    Write ASAP's train/val/test split (ensure no piece leakage)
    :param annot_dir:
    :param nasap_dir:
    :param out_dir:
    :param split_ratio:
    :return:
    """
    nasap_path_dict = annot_json_to_path_dict(annot_dir, nasap_dir, score_align_thres=0.7, perf_align_thres=0.69)
    nasap_splitter = NASAPSplitter(Path(nasap_dir) / 'metadata.csv', out_dir)
    return nasap_splitter.prepare_metadata(nasap_path_dict, split_ratio=split_ratio)


def main():
    # cllog.set_level(logging.INFO)
    annot_dir = '/Users/kurono/Documents/code/mbt+/output/bp-annot'
    # nasap_dir = '/Users/kurono/Documents/code/data/nasap_bp'
    nasap_dir = '/Users/kurono/Documents/code/data/nasap'
    out_dir = '/Users/kurono/Documents/code/mbt+/output/test-meta'
    write_nasap_split(annot_dir, nasap_dir, out_dir)


if __name__ == "__main__":
    main()
