"""
Author: Lynn Ye
Created on: 2026/4/8
Brief: create data split using Beyer et. al.'s data split
"""

import logging
from tqdm import tqdm
import os
import pretty_midi
from pathlib import Path
import pandas as pd
from mq.data_prep.nasap.split_nasap import annot_json_to_path_dict
from mq.data_prep.split_asap import collect_asap_grouped_files
from mq.util.logger import cllog

TEST_PIECE_IDS = [15, 78, 159, 172, 254, 288, 322, 374, 395, 399, 411, 418, 452, 478]


class SplitMIDI2ScoreDATA:
    def __init__(self, acpas_main_path, nasap_meta_path, use_acpas=True, print_full_stats=False):
        self.acpas_main_path = acpas_main_path
        meta_r = pd.read_csv(os.path.join(acpas_main_path, 'metadata_R.csv'))
        meta_s = pd.read_csv(os.path.join(acpas_main_path, 'metadata_S.csv'))
        self.data_paths = pd.concat([meta_r, meta_s], ignore_index=True)
        self.use_acpas = use_acpas
        self.print_full_stats = print_full_stats
        self.nasap_meta = pd.read_csv(nasap_meta_path)
        self.folder_to_meta = (
            self.nasap_meta[["folder", "composer", "title"]]
            .drop_duplicates()
            .set_index("folder")
            .to_dict("index")
        )
        self.meta = None

    def get_split_label(self, piece_id):
        """
        New logic to determine split based on piece_id
        """
        if piece_id in TEST_PIECE_IDS:
            return "test"
        elif piece_id % 10 == 0:
            return "validation"
        else:
            return "train"

    def prepare_meta(self, nasap_path_dict):
        cllog.info("Start Beyer et. al. data split preparation")
        rows = []

        # --- PART 1: Handle nASAP ---
        for folder_key, folder_data in nasap_path_dict.items():
            if folder_key not in self.folder_to_meta:
                continue

            n_info = self.folder_to_meta[folder_key]
            composer = n_info["composer"]
            clean_title = n_info["title"]

            # Filtering known problematic files
            if clean_title in ['Miroirs_3_Une_Barque', 'Transcendental_Etudes_9', 'Kreisleriana_3', 'Kreisleriana_1',
                               # 'Images_Book_1_1_Reflets_dans_lEau' # Removed because this is in the test set!
                               # to reproduce Beyer's eval results, we include it
                               ]:
                continue

            performers = folder_data.get("performers", {})
            for perf_id, paths in performers.items():
                # Find the piece_id from ACPAS metadata to apply new split logic
                match = self.data_paths[
                    (self.data_paths['source'] == 'ASAP') &
                    (self.data_paths['performance_MIDI_external'].str.contains(perf_id, na=False))
                    ]

                if not match.empty:
                    piece_id = match['piece_id'].values[0]
                    acpas_perf_id = match['performance_id'].values[0]
                    final_title = match['title'].values[0]
                    split_label = self.get_split_label(piece_id)
                else:
                    cllog.warn(f"No ACPAS match for {perf_id}, defaulting to train")
                    acpas_perf_id = f"nasap_gen_{perf_id}"
                    final_title = clean_title
                    split_label = "train"

                rows.append({
                    "midi_path": paths.get("perf_path"),
                    "annot_path": paths.get("annot_path"),
                    "source": "nASAP",
                    "composer": composer,
                    "title": final_title,
                    "id": acpas_perf_id,
                    "split": split_label,
                    "piece_id": piece_id if not match.empty else -1
                })

        # --- PART 2: Handle CPM and MAPS ---
        if self.use_acpas:
            other_sources = self.data_paths[self.data_paths['source'].isin(['CPM', 'MAPS'])]

            for _, row in other_sources.iterrows():
                midi_path = os.path.join(self.acpas_main_path, row['folder'], row['performance_MIDI'])

                # Apply new split logic
                split_label = self.get_split_label(row['piece_id'])

                rows.append({
                    "midi_path": midi_path,
                    "annot_path": None,
                    "source": row['source'],
                    "composer": row['composer'],
                    "title": row['title'],
                    "id": row['performance_id'],
                    "split": split_label,
                    "piece_id": row['piece_id']
                })

        self.meta = pd.DataFrame(rows)
        self._print_stats()
        return self.meta

    def _count_total_notes(self, df, column_name):
        """
        Iterates through MIDI files in a dataframe column and counts all notes.
        """
        if not self.print_full_stats: return 0
        total_notes = 0
        # Filter out None/NaN and ensure the file actually exists on disk
        valid_paths = [p for p in df[column_name].dropna() if os.path.exists(p)]

        if not valid_paths:
            return 0

        desc = f"Counting notes in {column_name}"
        for path in tqdm(valid_paths, desc=desc, leave=False):
            try:
                mid = pretty_midi.PrettyMIDI(path)
                # Sum notes across all instrument tracks (piano, sustain, etc.)
                for instrument in mid.instruments:
                    total_notes += len(instrument.notes)
            except Exception as e:
                cllog.warn(f"Could not read MIDI {path}: {e}")
                continue

        return total_notes

    def _print_stats(self):
        if self.meta is None:
            print("No metadata available. Run prepare_meta() first.")
            return

        splits = ['train', 'validation', 'test']
        stats_data = []

        print("\nCalculating dataset statistics (this may take a minute)...")

        for s in splits:
            subset = self.meta[self.meta['split'] == s]

            num_perfs = len(subset)
            num_pieces = subset['piece_id'].nunique()

            # Calculate raw counts
            p_notes_raw = self._count_total_notes(subset, 'midi_path')
            s_notes_raw = self._count_total_notes(subset, 'annot_path')

            # Scale to 10^3 as per the LaTeX table requirement
            stats_data.append({
                'split': s.capitalize(),
                'perfs': num_perfs,
                'pieces': num_pieces,
                'p_notes': p_notes_raw / 1000,
                's_notes': s_notes_raw / 1000
            })

        # Create Summary DataFrame
        df_stats = pd.DataFrame(stats_data).set_index('split')

        # Calculate Totals
        total_row = df_stats.sum()
        df_stats.loc['Total'] = total_row

        # --- Print Structured Output ---
        # Using the exact labels from your LaTeX table
        rows = [
            ('perfs', 'Performances'),
            ('pieces', 'Distinct pieces'),
            ('p_notes', 'P-MIDI Notes (10^3)'),
            ('s_notes', 'Score Notes (10^3)')
        ]

        print("\n" + "=" * 65)
        print(f"{'Dataset':<25} | {'Train':>8} | {'Val':>8} | {'Test':>8} | {'Total':>8}")
        print("-" * 65)

        for key, label in rows:
            # Extract values for the current row
            tr = df_stats.loc['Train', key]
            vl = df_stats.loc['Validation', key]
            ts = df_stats.loc['Test', key]
            to = df_stats.loc['Total', key]

            # Format: Integers for counts, 1 decimal for scaled notes
            if "Notes" in label:
                print(f"{label:<25} | {tr:>8.1f} | {vl:>8.1f} | {ts:>8.1f} | {to:>8.1f}")
            else:
                print(f"{label:<25} | {tr:>8.0f} | {vl:>8.0f} | {ts:>8.0f} | {to:>8.0f}")

        print("=" * 65 + "\n")


class SplitMIDI2ScoreSBeat:
    def __init__(self, acpas_main_path, asap_meta_path):
        """
        Modified to use piece_id based data split
        """
        self.acpas_main_path = acpas_main_path

        # ACPAS reference files (No longer using distinct_pieces.csv)
        meta_r = pd.read_csv(os.path.join(acpas_main_path, 'metadata_R.csv'))
        meta_s = pd.read_csv(os.path.join(acpas_main_path, 'metadata_S.csv'))
        self.data_paths = pd.concat([meta_r, meta_s], ignore_index=True)

        # Official ASAP metadata for folder/title lookup
        self.asap_meta = pd.read_csv(asap_meta_path)
        self.folder_to_meta = (
            self.asap_meta[["folder", "composer", "title"]]
            .drop_duplicates()
            .set_index("folder")
            .to_dict("index")
        )
        self.meta = None

    def get_split_label(self, piece_id):
        """
        Logic: Specific IDs for test, multiples of 10 for validation, rest for train.
        """
        if piece_id in TEST_PIECE_IDS:
            return "test"
        elif piece_id % 10 == 0:
            return "validation"
        else:
            return "train"

    def prepare_meta(self, asap_dict):
        """
        :param asap_dict: dictionary from collect_asap_grouped_files
        """
        rows = []

        # --- PART 1: Process ASAP Files ---
        for folder_key, folder_data in asap_dict.items():
            if folder_key not in self.folder_to_meta:
                continue

            asap_info = self.folder_to_meta[folder_key]
            composer = asap_info["composer"]
            asap_title = asap_info["title"]

            performers = folder_data.get("performers", {})
            for perf_id, paths in performers.items():
                # Find piece_id in ACPAS data to determine split
                match = self.data_paths[
                    (self.data_paths['source'] == 'ASAP') &
                    (self.data_paths['performance_MIDI_external'].str.contains(perf_id, na=False))
                    ]

                if not match.empty:
                    piece_id = match['piece_id'].values[0]
                    perf_uuid = match['performance_id'].values[0]
                    final_title = match['title'].values[0]
                    split_label = self.get_split_label(piece_id)
                else:
                    # Fallback for files not in ACPAS mapping
                    raise Exception("Unmatched ASAP file")
                    perf_uuid = f"asap_ext_{perf_id}"
                    final_title = asap_title
                    split_label = "train"

                rows.append({
                    "midi_path": paths.get("perf_path"),
                    "annot_path": paths.get("annot_path"),
                    "source": "ASAP",
                    "composer": composer,
                    "title": final_title,
                    "id": perf_uuid,
                    "split": split_label,
                    "piece_id": piece_id if not match.empty else -1
                })

        # --- PART 2: Handle CPM and MAPS ---
        other_sources = self.data_paths[self.data_paths['source'].isin(['CPM', 'MAPS'])]

        for _, row in other_sources.iterrows():
            midi_path = os.path.join(self.acpas_main_path, row['folder'], row['performance_MIDI'])

            # Apply identical split logic based on piece_id
            split_label = self.get_split_label(row['piece_id'])

            rows.append({
                "midi_path": midi_path,
                "annot_path": None,
                "source": row['source'],
                "composer": row['composer'],
                "title": row['title'],
                "id": row['performance_id'],
                "split": split_label,
                "piece_id": row['piece_id']
            })

        self.meta = pd.DataFrame(rows)
        self._print_stats()
        return self.meta

    def _print_stats(self):
        print("\n" + "=" * 30)
        print(" DATASET STATISTICS (ID-BASED SPLIT) ")
        print("=" * 30)

        counts = self.meta['split'].value_counts()
        for s in ['train', 'validation', 'test']:
            print(f"  - {s.capitalize()}: {counts.get(s, 0)}")

        if not self.meta.empty:
            ctab = pd.crosstab(self.meta['split'], self.meta['source'], normalize='index') * 100
            print("\nSource Distribution per Split (%):")
            print(ctab.round(2).to_string())
        print("=" * 30 + "\n")


def split_midi2score_beat():
    asap_dir = '/Users/kurono/Documents/code/data/asap-dataset'
    acpas_dir = '/Users/kurono/Documents/code/data/ACPAS-dataset'
    out_dir = '/Users/kurono/Documents/code/mbt+/output/beat-pm2s'
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    cllog.set_level(logging.INFO)

    # Initialize splitter
    splitter = SplitMIDI2ScoreSBeat(
        acpas_main_path=acpas_dir,
        asap_meta_path=os.path.join(asap_dir, 'metadata.csv')
    )

    # Collect local ASAP files
    asap_files = collect_asap_grouped_files(asap_dir)

    # Prepare combined metadata
    meta = splitter.prepare_meta(asap_files)

    # Save
    save_path = Path(out_dir, "metadata.csv")
    meta.to_csv(save_path, index=False)
    print(f"Metadata saved to {save_path}")


def main():
    # annot_dir = '/Users/kurono/Documents/code/mbt+/output/bp-annot'
    annot_dir = '/Users/kurono/Documents/code/mbt+/output/bp-annot-plus'

    nasap_dir = '/Users/kurono/Documents/code/data/nasap'
    out_dir = '/Users/kurono/Documents/code/mbt+/output/bp-pm2s'
    # out_dir = '/Users/kurono/Documents/code/mbt+/output/bp-pm2s-asap-only'
    # out_dir = '/Users/kurono/Documents/code/mbt+/output/bp-pm2s-plus'

    cllog.set_level(logging.INFO)
    acpas_split = SplitMIDI2ScoreDATA(acpas_main_path='/Users/kurono/Documents/code/data/ACPAS-dataset',
                                      nasap_meta_path='/Users/kurono/Documents/code/data/nasap/metadata.csv',
                                      use_acpas=True,
                                      print_full_stats=False,
                                      # use_acpas=False
                                      )
    nasap_path_dict = annot_json_to_path_dict(annot_dir, nasap_dir, score_align_thres=0.7, perf_align_thres=0.69)
    meta = acpas_split.prepare_meta(nasap_path_dict)
    save_path = Path(out_dir, "metadata.csv")
    meta.to_csv(save_path, index=False)
    print(f"\nMetadata saved to {save_path}")


if __name__ == "__main__":
    main()
    # split_midi2score_beat()
