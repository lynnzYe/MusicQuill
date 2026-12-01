"""
Author: Lynn Ye
Created on: 2026/3/16
Brief: 
"""

from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict
import os
import json
from mq.config import RD_SEED
from mq.util.logger import cllog


class ASAPSplitter:
    def __init__(self, asap_meta_path, out_dir=None):
        """
        asap_metadata_csv: path to official ASAP metadata.csv
        """
        self.out_dir = out_dir
        if self.out_dir:
            Path(self.out_dir).mkdir(parents=True, exist_ok=True)

        # Load official ASAP metadata
        self.nasap_metadata = pd.read_csv(asap_meta_path)

        # We only need folder -> (composer, title)
        self.folder_to_meta = (
            self.nasap_metadata[["folder", "composer", "title"]]
            .drop_duplicates()
            .set_index("folder")
            .to_dict("index")
        )

        self.metadata = None

    def prepare_metadata(self, asap_dict, split_ratio=(0.8, 0.1, 0.1)):
        """
        :param asap_dict: dict.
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

        for folder_key, piece_data in asap_dict.items():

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


def get_asap_piece_name(npath, asap_base="/asap/"):
    assert asap_base in npath
    return npath.split(asap_base)[-1].rsplit('/', 1)[0]


def collect_asap_grouped_files(data_dir, key=None, negative_key=None):
    """
    data structure:
    {
        SCORE_NAME: {
            'xml_path': path,
            'midi_score': path,
            'performers': {
                PERFORMER_ID: {
                    'perf_path': path,
                    'annot_path': path
                },
                ...
            }
        }
    }
    :param data_dir:
    :param key:
    :param negative_key:
    :return:
    """
    nasap_base = data_dir.rsplit('/', 1)[-1] + '/'
    fpath_data = {}
    if key is None:
        key = []
    if negative_key is None:
        negative_key = []

    for root, dirs, files in os.walk(data_dir):
        if not files or 'midi_score.mid' not in files:
            continue
        score_name = get_asap_piece_name(root + '/', nasap_base)
        score_data = {
            'xml_path': os.path.join(root, 'xml_score.musicxml'),
            'midi_score': os.path.join(root, 'midi_score.mid'),
            'performers': {}
        }
        assert os.path.exists(score_data['xml_path']) and os.path.exists(score_data['midi_score'])
        for file in files:
            if 'midi_score' in file: continue
            if '.mid' not in file: continue
            align_key = file.rsplit('.', 1)[0]
            score_data['performers'][align_key] = {
                'perf_path': root + '/' + align_key + '.mid',
                'annot_path': os.path.join(root, align_key + '_annotations.txt')
            }
            assert os.path.exists(score_data['performers'][align_key]['perf_path'])
            assert os.path.exists(score_data['performers'][align_key]['annot_path'])
        fpath_data[score_name] = score_data

    return fpath_data


def main():
    splitter = ASAPSplitter('/Users/kurono/Documents/code/data/asap/metadata.csv',
                            out_dir='/Users/kurono/Documents/code/mbt+/output/asap-based')
    splitter.prepare_metadata(asap_dict=collect_asap_grouped_files(
        '/Users/kurono/Documents/code/data/asap'
    ))
    print("Hello, world!")


if __name__ == "__main__":
    main()
