"""
Author: Lynn Ye
Created on: 2026/3/18
Brief: 
"""
import logging
import os
from pathlib import Path

import pandas as pd

from mq.data_prep.nasap.split_nasap import annot_json_to_path_dict
from mq.data_prep.split_asap import collect_asap_grouped_files
from mq.util.logger import cllog


class SplitACPAS:
    def __init__(self, acpas_main_path, nasap_meta_path):
        """
        We use the data split ACPAS provides. However, instead of ASAP files, we work with nASAP
        """
        self.acpas_main_path = acpas_main_path
        self.split = pd.read_csv(os.path.join(acpas_main_path, 'distinct_pieces.csv'))
        meta_r = pd.read_csv(os.path.join(acpas_main_path, 'metadata_R.csv'))
        meta_s = pd.read_csv(os.path.join(acpas_main_path, 'metadata_S.csv'))
        self.data_paths = pd.concat([meta_r, meta_s], ignore_index=True)

        self.nasap_meta = pd.read_csv(nasap_meta_path)

        # Map folder keys to metadata for easy lookup
        self.folder_to_meta = (
            self.nasap_meta[["folder", "composer", "title"]]
            .drop_duplicates()
            .set_index("folder")
            .to_dict("index")
        )
        self.meta = None

    def prepare_meta(self, nasap_path_dict):
        """
        Populates self.meta by aligning nASAP folders and including CPM/MAPS from ACPAS meta.
        """
        rows = []

        # --- PART 1: Handle nASAP (High priority, custom paths) ---
        for folder_key, folder_data in nasap_path_dict.items():
            if folder_key not in self.folder_to_meta:
                continue

            n_info = self.folder_to_meta[folder_key]
            composer = n_info["composer"]
            clean_title = n_info["title"]
            if clean_title in ['Miroirs_3_Une_Barque', 'Transcendental_Etudes_9', 'Kreisleriana_3',
                               'Images_Book_1_1_Reflets_dans_lEau', 'Kreisleriana_1']:
                # - Ravel Mirois 3 (0.17 notes has quantization error)
                # - Liszt Transcendental Etude 9 (~0.17% quantization error)
                # - Kreisleriana 3 & 3_no_repeat (0.17%)
                # - Debussy Images Reflets dans lEau (0.16% quant. err)
                # - Schumann Kresleriana xml 1/3 wrong, 0.11% quant err
                continue

            # Find split in distinct_pieces
            split_row = self.split[
                (self.split['composer'] == composer) &
                (self.split['ASAP_title'].str.contains(clean_title, na=False, case=False))
                ].head(1)

            if split_row.empty:
                cllog.warn("Cannot find split for:", composer, clean_title)
            split_label = split_row['split'].values[0] if not split_row.empty else "unknown"
            final_title = split_row['ASAP_title'].values[0] if not split_row.empty else n_info["title"]

            performers = folder_data.get("performers", {})
            for perf_id, paths in performers.items():
                match = self.data_paths[
                    (self.data_paths['source'] == 'ASAP') &
                    (self.data_paths['performance_MIDI_external'].str.contains(perf_id, na=False)) &
                    (self.data_paths['title'].str.contains(clean_title, na=False))
                    ]
                acpas_perf_id = match['performance_id'].values[0] if not match.empty else f"nasap_gen_{perf_id}"

                rows.append({
                    "midi_path": paths.get("perf_path"),
                    "annot_path": paths.get("annot_path"),
                    "source": "nASAP",
                    "composer": composer,
                    "title": final_title,
                    "id": acpas_perf_id,
                    "split": split_label
                })

        # --- PART 2: Handle CPM and MAPS (from ACPAS metadata) ---
        # We filter the combined metadata for sources that aren't 'ASAP' (since we use nASAP instead)
        other_sources = self.data_paths[self.data_paths['source'].isin(['CPM', 'MAPS'])]

        for _, row in other_sources.iterrows():
            midi_path = os.path.join(self.acpas_main_path, row['folder'], row['performance_MIDI'])
            assert os.path.exists(midi_path)
            rows.append({
                "midi_path": midi_path,
                # or performance_MIDI_external depending on your local setup
                "annot_path": None,
                "source": row['source'],
                "composer": row['composer'],
                "title": row['title'],
                "id": row['performance_id'],
                "split": row['split']
            })

        self.meta = pd.DataFrame(rows)
        self._print_stats()
        return self.meta

    def _print_stats(self):
        print("\n" + "=" * 30)
        print(" DATASET STATISTICS ")
        print("=" * 30)

        # 1. nASAP specific counts
        nasap_only = self.meta[self.meta['source'] == 'nASAP']
        nasap_counts = nasap_only['split'].value_counts()

        print(f"nASAP Split Counts:")
        for s in ['train', 'validation', 'test']:
            print(f"  - {s.capitalize()}: {nasap_counts.get(s, 0)}")

        print("-" * 30)

        # 2. Source percentage per split
        # We create a cross-tabulation (rows=split, cols=source)
        ctab = pd.crosstab(self.meta['split'], self.meta['source'], normalize='index') * 100

        print("Source Distribution per Split (%):")
        # Ensure we only show relevant splits and sources that exist
        available_splits = [s for s in ['train', 'validation', 'test'] if s in ctab.index]
        print(ctab.loc[available_splits].round(2).to_string())
        print("=" * 30 + "\n")


class SplitACPASBeat:
    def __init__(self, acpas_main_path, asap_meta_path):
        """
        Aligns ASAP performances with ACPAS split labels and includes CPM/MAPS.
        """
        self.acpas_main_path = acpas_main_path

        # ACPAS reference files
        self.split = pd.read_csv(os.path.join(acpas_main_path, 'distinct_pieces.csv'))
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

    def prepare_meta(self, asap_dict):
        """
        :param asap_dict: dictionary from collect_asap_grouped_files
        """
        rows = []

        # --- PART 1: Process ASAP Files ---
        for folder_key, folder_data in asap_dict.items():
            if folder_key not in self.folder_to_meta:
                cllog.warn(f"Folder {folder_key} not in official ASAP metadata")
                continue

            asap_info = self.folder_to_meta[folder_key]
            composer = asap_info["composer"]
            asap_title = asap_info["title"]

            # 1. Determine the Split for this Piece
            # Look up composer + title in ACPAS distinct_pieces
            split_row = self.split[
                (self.split['composer'] == composer) &
                (self.split['ASAP_title'].str.contains(asap_title, na=False, case=False))
                ].head(1)

            if split_row.empty:
                cllog.warn(f"No ACPAS split found for: {composer} - {asap_title}")
                split_label = "unknown"
                final_title = asap_title
            else:
                split_label = split_row['split'].values[0]
                final_title = split_row['ASAP_title'].values[0]

            # 2. Add each performer
            performers = folder_data.get("performers", {})
            for perf_id, paths in performers.items():
                # Try to find the exact ACPAS performance ID for this MIDI
                match = self.data_paths[
                    (self.data_paths['source'] == 'ASAP') &
                    (self.data_paths['performance_MIDI_external'].str.contains(perf_id, na=False)) &
                    (self.data_paths['title'].str.contains(asap_title, na=False))
                    ]

                perf_uuid = match['performance_id'].values[0] if not match.empty else f"asap_{perf_id}"

                rows.append({
                    "midi_path": paths.get("perf_path"),
                    "annot_path": paths.get("annot_path"),
                    "source": "ASAP",
                    "composer": composer,
                    "title": final_title,
                    "id": perf_uuid,
                    "split": split_label
                })

        # --- PART 2: Handle CPM and MAPS ---
        other_sources = self.data_paths[self.data_paths['source'].isin(['CPM', 'MAPS'])]

        for _, row in other_sources.iterrows():
            # Construct local path to CPM/MAPS MIDI
            midi_path = os.path.join(self.acpas_main_path, row['folder'], row['performance_MIDI'])

            # For CPM/MAPS, annotation paths might be different or None depending on task
            rows.append({
                "midi_path": midi_path,
                "annot_path": None,  # ACPAS doesn't usually provide separate beat txt for these
                "source": row['source'],
                "composer": row['composer'],
                "title": row['title'],
                "id": row['performance_id'],
                "split": row['split']
            })

        self.meta = pd.DataFrame(rows)
        self._print_stats()
        return self.meta

    def _print_stats(self):
        print("\n" + "=" * 30)
        print(" DATASET STATISTICS (ASAP-BASED) ")
        print("=" * 30)
        counts = self.meta['split'].value_counts()
        for s in ['train', 'validation', 'test']:
            print(f"  - {s.capitalize()}: {counts.get(s, 0)}")

        ctab = pd.crosstab(self.meta['split'], self.meta['source'], normalize='index') * 100
        print("\nSource Distribution per Split (%):")
        print(ctab.round(2).to_string())
        print("=" * 30 + "\n")


def split_acpas_beat():
    asap_dir = '/Users/kurono/Documents/code/data/asap-dataset'
    acpas_dir = '/Users/kurono/Documents/code/data/ACPAS-dataset'
    out_dir = '/Users/kurono/Documents/code/mbt+/output/beat-acpas'
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    cllog.set_level(logging.INFO)

    # Initialize splitter
    splitter = SplitACPASBeat(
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
    annot_dir = '/Users/kurono/Documents/code/mbt+/output/bp-annot'
    nasap_dir = '/Users/kurono/Documents/code/data/nasap_bp'
    out_dir = '/Users/kurono/Documents/code/mbt+/output/bp-acpas'

    cllog.set_level(logging.INFO)
    acpas_split = SplitACPAS(acpas_main_path='/Users/kurono/Documents/code/data/ACPAS-dataset',
                             nasap_meta_path='/Users/kurono/Documents/code/data/nasap/metadata.csv')
    nasap_path_dict = annot_json_to_path_dict(annot_dir, nasap_dir, score_align_thres=0.7, perf_align_thres=0.69)
    meta = acpas_split.prepare_meta(nasap_path_dict)
    save_path = Path(out_dir, "metadata.csv")
    meta.to_csv(save_path, index=False)
    print(f"\nMetadata saved to {save_path}")


if __name__ == "__main__":
    # main()
    split_acpas_beat()
