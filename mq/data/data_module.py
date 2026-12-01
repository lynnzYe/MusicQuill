"""
Author: Lynn Ye
Created on: 2026/3/16
Brief: 
"""

import pytorch_lightning as pl
from mq.config import model_config, parse_config_field, OUT_DIR
from mq.util.mapper import DATA_CLS_MAP
import torch

from tqdm import tqdm

from mq.util.model import parse_config_param

DEFAULT_BATCH_SIZE = 64


class DataModule(pl.LightningDataModule):
    def __init__(self, data_dir, config_name):
        super().__init__()
        self.data_dir = data_dir
        self.config_name = config_name
        self.train_dataset = None
        self.validation_dataset = None
        self.test_dataset = None

    def setup(self, stage: str) -> None:
        if stage == "fit" or stage is None:
            if self.train_dataset is None:
                self.train_dataset = self._get_dataset("train")
            if self.validation_dataset is None:
                self.validation_dataset = self._get_dataset("validation")
        if stage == "test" or stage is None:
            if self.test_dataset is None:
                self.test_dataset = self._get_dataset("test")

    def _get_dataset(self, split):
        assert split in ['train', 'validation', 'test']
        dataset_key = parse_config_field(config_name=self.config_name, field='dataset', strict=True)
        dataset_constr = DATA_CLS_MAP[dataset_key]
        filtered_config = parse_config_param(config_dict=model_config[self.config_name],
                                             constr=dataset_constr)
        dataset = dataset_constr(feature_folder=self.data_dir, split=split, **filtered_config)
        return dataset

    def train_dataloader(self):
        dataloader = torch.utils.data.dataloader.DataLoader(
            self.train_dataset,
            batch_size=model_config[self.config_name].get('batch_size', DEFAULT_BATCH_SIZE),
            shuffle=True,
            num_workers=model_config[self.config_name].get("num_workers", 1),
            drop_last=True,
            persistent_workers=True
        )
        return dataloader

    def val_dataloader(self):
        dataloader = torch.utils.data.dataloader.DataLoader(
            self.validation_dataset,
            batch_size=model_config[self.config_name].get('batch_size', DEFAULT_BATCH_SIZE),
            shuffle=False,
            num_workers=model_config[self.config_name].get("num_workers", 1),
            drop_last=self.config_name == 'beat_ss_db',
            persistent_workers=True
        )
        return dataloader

    def test_dataloader(self):
        dataloader = torch.utils.data.dataloader.DataLoader(
            self.test_dataset,
            batch_size=1 if self.config_name == 'beat_ss_db' else model_config[self.config_name].get('batch_size', DEFAULT_BATCH_SIZE),
            shuffle=False,
            num_workers=0 if self.config_name == 'beat_ss_db' else model_config[self.config_name].get("num_workers", 1),
            drop_last=False,
            persistent_workers=self.config_name != 'beat_ss_db'
        )
        return dataloader


def main():
    module = DataModule(OUT_DIR + '/features', config_name='beat_ss_db')
    train_dataloader = module.train_dataloader()
    for i in tqdm(train_dataloader):
        feat, label = i
        pass


if __name__ == "__main__":
    main()
