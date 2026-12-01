"""
Author: Lynn Ye
Created on: 2026/2/17
Brief: 
"""

import logging
import os
import warnings
from pathlib import Path
import yaml
from dotenv import load_dotenv

LOG_LEVEL = logging.DEBUG
DOTENV_PATH = os.path.join(Path(__file__).resolve().parent, ".env")
assert os.path.exists(DOTENV_PATH), "Create .env file to define your paths (data dir, model ckpt etc.)"
load_dotenv(os.path.join(Path(__file__).resolve().parent, ".env"))
dotenv_config = {key: os.getenv(key) for key in [
    "DEBUG_DIR",
    "DATA_DIR",
    "TRAIN_NAME"
]}

warnings.filterwarnings("ignore", category=UserWarning, module='pkg_resources')

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = f'{ROOT}/local_data'
OUT_DIR = f'{ROOT}/output'
RD_SEED = 52

model_config = yaml.safe_load(open(f'{ROOT}/model_config.yaml'))  # model setup, for experiments

##################
## Token config ##
##################

# Time-related
TIME_RESOLUTION = 100
MAX_TIME_IN_SECONDS = 20
MAX_DURATION_IN_SECONDS = 5

MAX_TIME = TIME_RESOLUTION * MAX_TIME_IN_SECONDS
MAX_DUR = TIME_RESOLUTION * MAX_DURATION_IN_SECONDS

# Pitch related
MIN_PIANO_PITCH = 21
MAX_PIANO_PITCH = 108


def numerify(val, field):
    if field == 'learning_rate':
        return float(val)
    elif str(val).isnumeric():
        return float(val)
    return val


def parse_config_field(*, config_name=None, field=None, default=None, strict=False):
    assert config_name is not None and field is not None

    type_exist = config_name in model_config.keys()
    key_exist = field in model_config[config_name].keys()
    if strict:
        assert type_exist and key_exist
    if not type_exist or not key_exist:
        return default
    return numerify(model_config[config_name][field], field)
