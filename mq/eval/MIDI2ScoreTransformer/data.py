"""
This file contains a torch.utils.data.Dataset wrapper for the
ASAP dataset, which is a collection of MIDI files and corresponding MusicXML files.

The first run is significantly slower as metadata and caches are built.
Subsequent runs are much faster.
"""
from functools import lru_cache
from tqdm import tqdm
from joblib import Parallel, delayed
import hashlib
import json
import os
import random
from typing import Dict, Optional, Tuple, Union

import pandas as pd
import torch
from music21 import key, pitch
from torch.utils.data import Dataset

SKIP = set(["{ASAP}/Glinka/The_Lark/Denisova10M.mid", "{ASAP}/Glinka/The_Lark/Kleisen07M.mid"])

TEST_PIECE_IDS = [15, 78, 159, 172, 254, 288, 322, 374, 395, 399, 411, 418, 452, 478]
TO_IGNORE_INDICES = [152, 153, 154, 165, 166, 179, 180, 181, 332, 333, 334, 335, 349, 350,
                     351, 418, 419, 420, 426, 428, 429, 430, 472, 473, 474, 489, 490, 491,
                     516, 517, 518, 519, 520, 521, 522, 540, 541, 560, 609, 774, 798, 799,
                     800, 801, 802, 803, 819, 920, 921, 935, 936, 937, 938, 939, 940, 941,
                     979, 980, 981, 997, 998, 999, 1012, 1013, 1014, 1017, 1018]


class ASAPDataset(Dataset):
    """Implements a torch-compatible interface to the ASAP Dataset"""

    def __init__(
            self,
            data_dir: str = "./data/",
            split: str = "train",
            seq_length: Optional[int] = None,
            cache: bool = True,
            padding: str = 'per-beat',
            augmentations: Dict[str, Union[float, Dict[str, float]]] = {},
            return_continous: bool = False,
            return_paths: bool = False,
            id: str = "diffusion_2024_04_18",
    ):
        """
        Parameters
        ----------
        data_dir : str (default='./data/')
            Path to the data directory
        split : str (default='train')
            Which split to use. One of ["all", "train", "validation", "test"]
        seq_length : Optional[int]
            If not None, will cut/pad to this length
        cache : bool (default=True)
            Whether to cache the parsed MIDI/MXL files
        padding : str (default='per-beat')
            How to pad the data. One of ["per-beat", "end", None]
        augmentations : Dict[str, Union[float, Dict[str, float]]]
            Augmentations to apply to the data. If a key is not given, the augmentation
            is ignored.
            Possible keys are ["transpose", "tempo_jitter", "onset_jitter", "random_crop", "random_shift"]
            - transpose: int
                Whether to transpose the data by a random amount up to the given value.
            - random_crop: Union[bool, int]
                Whether to crop the data to a random length between 16
            - tempo_jitter: Tuple[float, float]
                Whether to jitter the tempo by a random amount between the given values.
            - onset_jitter: float
                Whether to jitter the onset by a random amount according to the given value.
                Multiplicative (the intra-onset intervals are scaled by N(1,onset_jitter^2)).
        return_continous : bool (default=False)
            Whether to return the data as continous values, or as a dictionary of bucketed tensors.
        id : str (default="diffusion_2023_10_13")
            A unique identifier for the dataset. This is used to ensure that the cache is not
            reused between different datasets.
        """
        # Get metadata
        self.data_dir = data_dir
        self.split = split
        self.seq_length = seq_length
        self.cache = cache
        assert padding in ('per-beat', 'end', None)
        self.padding = padding
        self.augmentations = augmentations
        self.return_continous = return_continous
        self.return_paths = return_paths
        self.id = id
        self.metadata = self._load_metadata(data_dir, split)

        if self.cache:
            os.makedirs(os.path.join(data_dir, "cache"), exist_ok=True)

    def _load_metadata(self, data_dir: str, split: str) -> pd.DataFrame:
        data_real = pd.read_csv(data_dir + "/ACPAS-dataset/metadata_R.csv")
        data_synthetic = pd.read_csv(data_dir + "/ACPAS-dataset/metadata_S.csv")
        asap_annotations = json.load(
            open(data_dir + "/asap-dataset/asap_annotations.json")
        )
        UNALIGNED = set(
            "{ASAP}/" + k
            for k, v in asap_annotations.items()
            if not v["score_and_performance_aligned"]
        )
        # Filter
        data = pd.concat([data_real, data_synthetic])
        # Initial filtering
        data = data[(data["source"] == "ASAP") & data["aligned"]]
        data = data[~data["performance_MIDI_external"].isin(SKIP)]
        data = data[~data["performance_MIDI_external"].isin(UNALIGNED)]
        data = data.drop_duplicates(subset=["performance_MIDI_external"])
        # Filter by annotations
        data.reset_index(inplace=True)
        data.drop(TO_IGNORE_INDICES, inplace=True)

        # Select first piece from each composer for testing (may have multiple performances)
        # test_ids = data.groupby("composer").first()["piece_id"].values
        test_idx = data["piece_id"].isin(TEST_PIECE_IDS)

        if split == "all":
            return data
        elif split == "test":
            return data[test_idx]
        elif split == "validation":
            return data[(data["piece_id"] % 10 == 0) & (~data["piece_id"].isin(TEST_PIECE_IDS))]
        elif split == "train":
            d = data[(data["piece_id"] % 10 != 0) & (~data["piece_id"].isin(TEST_PIECE_IDS))]
            try:
                self.lengths = []
                for idx in range(len(d)):
                    sample = d.iloc[idx]
                    sample_path = sample["performance_MIDI_external"].replace(
                        "{ASAP}", f"{self.data_dir}asap-dataset"
                    )
                    # fmt: off
                    pkl_file = os.path.join(self.data_dir, "cache", f"{sha256(sample_path + self.id)}_.pkl")
                    # fmt: on
                    input_stream, output_stream = torch.load(pkl_file, weights_only=False)
                    self.lengths.append(len(input_stream['onset']))
                self.lengths = torch.FloatTensor(self.lengths)
            # When creating the cache for the first time, we don't have the lengths yet,
            # so we will just sample uniformly.
            except FileNotFoundError as e:
                self.lengths = torch.ones(len(d))
            return d
        else:
            raise ValueError(f"Invalid split: {split}")

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        raise NotImplementedError("We only use this to obtain midi paths using Beyer et. al.'s setting")


def sha256(string: str) -> str:
    h = hashlib.new("sha256")
    h.update(string.encode())
    return h.hexdigest()


if __name__ == "__main__":
    print("Initializing ASAPDataset")
    for split in ("all", "train", "validation", "test"):
        q = ASAPDataset("/Users/kurono/Documents/code/data", split)
        print(split, len(q))

    q = ASAPDataset("/Users/kurono/Documents/code/data", "test", seq_length=None, padding=None, cache=True, return_continous=True)
    print("Filling cache")
    # You can parallelize this loop, but you have to comment out both uses of lru_cache
    for i in tqdm(range(len(q))):
        q[i]
    # Parallel(n_jobs=8, verbose=10)(delayed(q.__getitem__)(i) for i in tqdm(range(len(q))))
