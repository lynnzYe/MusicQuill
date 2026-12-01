"""
Author: Lynn Ye
Created on: 2026/3/9
Brief: 
"""
import os
from pathlib import Path

import pandas as pd


class BPDataPreparation:
    def __init__(self, metadata_path, output_dir, delta=0):
        """
        :param delta: AMT's delta param in seconds.
         - delta = 0: online beat (phase) tracking
         - delta in [0, inf) anticipatory beat tracking
         - delta = inf: seq2seq offline beat tracking
        """
        assert os.path.exists(metadata_path), 'Requires meta_data.csv (for data split & paths)'
        self.metadata = pd.read_csv(metadata_path)
        self.out_dir = Path(output_dir)
        self.out_dir.mkdir(exist_ok=True, parents=True)
        self.delta = delta

    def dump_data(self, split):
        """
        Given metadata, tokenize all midi files in the split and output windows of tokens
        :param split: if the split is train, standard MIDI augmentations will be performed.
        """
        # 1. Gather all MIDI files and perform augmentation

        # 2. Separate into windows by MAX_TIME and shuffle

        # 3. Consume windows to generate a stream of tokens. Dump the stream by seq len

        pass


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
