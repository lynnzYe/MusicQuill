"""
Author: Lynn Ye
Created on: 2025/3/16
Brief:
"""
import argparse
import json
import logging
import warnings
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger, CSVLogger

from mq.config import model_config, dotenv_config, RD_SEED, parse_config_field
from mq.data.data_module import DataModule
from mq.trainmodule.lstm_module import BeatSSModule
from mq.trainmodule.seq2seq_module import BPTransformerModule
from mq.util.logger import cllog
from mq.util.model import configure_callbacks

pl.seed_everything(RD_SEED)
warnings.filterwarnings('ignore')

import torch


# torch.autograd.set_detect_anomaly(True)


def load_uc_state_dict(ckpt_path, device='cpu'):
    ckpt = torch.load(ckpt_path, map_location=device)
    if "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt
    return state_dict


#####################################################
# Route model types to different modules / monitors #
#####################################################
DATAMODULE_FACTORY = {
    'tflm': DataModule,
    'onlinembt': DataModule,
}

TRAINMODULE_FACTORY = {
    'tflm': BPTransformerModule,
    'onlinembt': BeatSSModule,
}

MODEL_MONITOR = {
    'tflm': 'val_acc',
    'onlinembt': 'val_f_b',
}

MODE_MONITOR = {
    'tflm': 'max',
    'onlinembt': 'max',
}


def create_train_module(config_name, model_type):
    return TRAINMODULE_FACTORY[model_type](config_name=config_name)


def sanity_checks(args):
    assert args.config_name in model_config.keys(), 'provide a model config in model_config.yaml'
    assert 'type' in model_config[args.config_name].keys(), 'require model type to route train/data module'
    model_type = model_config[args.config_name]['type']
    assert model_type in TRAINMODULE_FACTORY.keys() and model_type in DATAMODULE_FACTORY.keys(), (
            'plz route ' + model_type + " to proper train/data module (also monitors if applicable)")


def train(args, use_wandb=None):
    sanity_checks(args)
    use_wandb = use_wandb if use_wandb is not None else args.use_wandb
    train_dir = Path(args.train_dir)
    train_dir.mkdir(exist_ok=True, parents=True)

    # Data
    data_module = DATAMODULE_FACTORY.get(args.config_name, DataModule)(args.data_dir, config_name=args.config_name)

    # Model
    model_type = parse_config_field(config_name=args.config_name, field='type')
    train_module = create_train_module(config_name=args.config_name, model_type=model_type)

    # Logger
    wandb_logger = WandbLogger(
        entity=model_config['global']['wandb_entity'],
        project=model_config['global']['wandb_name'],
        name=f'{args.name}',
        save_dir=args.train_dir,
        id=args.resume_wandb_id,
        resume='allow'
    )

    # Create a copy of current model_config json at train_dir
    json.dump(model_config[args.config_name], open(args.train_dir + '/model_config.json', 'w'), indent=4)

    assert model_type in MODE_MONITOR.keys() and model_type in MODEL_MONITOR.keys(), \
        'make sure save topk defined with proper metric, else checkpoint may not save last weird bug.'
    # Trainer
    trainer = pl.Trainer(
        default_root_dir=args.train_dir,
        logger=wandb_logger if use_wandb else CSVLogger(args.train_dir),
        max_epochs=args.nepoch,
        log_every_n_steps=50,
        reload_dataloaders_every_n_epochs=parse_config_field(config_name=args.config_name, field='reload_dataloader',
                                                             strict=False, default=False),
        check_val_every_n_epoch=args.eval_n_epoch,
        callbacks=configure_callbacks(
            save_dir=args.train_dir,
            prefix=args.name,
            monitor=MODEL_MONITOR[model_type] if model_type in MODEL_MONITOR.keys() else 'val_loss',
            mode=MODE_MONITOR[model_type] if model_type in MODE_MONITOR.keys() else 'min'
        ),
        accelerator=args.device,
        # gradient_clip_val=1.0,
        # gradient_clip_algorithm='norm'
    )

    # Train
    trainer.fit(train_module, data_module, ckpt_path=args.resume_ckpt)


def create_argparser():
    parser = argparse.ArgumentParser(description='Train a model.')

    parser.add_argument('--train_dir', type=str, help='Workspace directory.')
    parser.add_argument('--resume_ckpt', type=str, help='Resume ckpt path.', default=None)
    parser.add_argument('--use_wandb', action=argparse.BooleanOptionalAction, default=True)  # or --no-use_wandb to skip
    parser.add_argument('--resume_wandb_id', type=str, help='Resume ckpt path.', default=None)
    parser.add_argument('--config_name', type=str, default=None,
                        help='default types: [unconditional, chord, rtp, score]. '
                             'You may optionally set up a custom model type in yaml to test specific configurations')
    parser.add_argument('--data_dir', type=str, help='Data directory.')
    parser.add_argument('--nepoch', type=int, default=1000, help='Num epochs.')
    parser.add_argument('--eval_n_epoch', type=int, default=20, help='Eval per n epochs.')
    parser.add_argument('--name', type=str, default='', help='Custom name (short) to be displayed on wandb')
    parser.add_argument('--device', type=str, default='auto', help='Specify device (cpu, gpu, auto)')
    parser.add_argument('--val_check_interval', type=float, default=None,
                        help='Maybe you want to log within epoch for large ones')

    parser.add_argument(
        '--uc_ckpt_path',
        type=str,
        default='',
        help='Path to a pretrained UC checkpoint.'
             'If empty, chord model is trained from scratch.'
    )
    parser.add_argument(
        '--freeze_uc',
        type=bool,
        default=False,
        help='If set, freeze the UC core inside the chord model.'
    )

    return parser


def main():
    cllog.set_level(logging.INFO)
    if __debug__:
        cllog.warn("You are not running train in optimized mode. Consider using python -O train.py")
    parser = create_argparser()
    args = parser.parse_args()
    if args.config_name not in model_config.keys():
        raise Exception(f"{args.config_name} config not found. Update config.yaml")

    train(args)


def debug_main():
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)} is available.")
        device = torch.device("cuda")
        raise Exception("You are running debug train!")
    print("\x1B[33m[Warning]\033[0m You are running debug train!")
    cllog.set_level(logging.DEBUG)
    parser = create_argparser()
    args = parser.parse_args()

    # Drop note seems to be a crucial augmentation strategy, else overfit
    # So, future model all assumed to be randomly dropping notes
    # args.name = 'multbp-beatguide'
    # args.name = 'quanbp'
    # args.name = 'multstagebp'
    # args.name = 'abs_lm_debug'
    # args.name = 'abs_lm_debug_vanilla'
    # args.name = 'abs_lm_debug_rope_paired'
    # args.name = 'abs_lm_medium_vanilla'
    # args.name = 'dt_lm_debug_vanilla'
    # args.name = 'abs_lm_ss_debug_vanilla'
    # args.name = 'abs_bert_debug_vanilla'
    # args.name = 'abs_bert_bt_debug_vanilla'
    # args.name = 'dt_lm_debug_vanilla_weighted'
    # args.name = 'dt_lm_cross_rope_larger_plus'

    args.name = 'beat_ss_db'
    args.config_name = 'beat_ss_db'

    args.train_dir = dotenv_config['DEBUG_DIR'] + f'/{args.name}'

    # args.data_dir = dotenv_config['DATA_DIR'] + '/asap-based/mbt'
    # args.data_dir = dotenv_config['DATA_DIR'] + '/bp-data/multilevelbp'
    # args.data_dir = dotenv_config['DATA_DIR'] + '/bp-acpas/multbp'
    # args.data_dir = dotenv_config['DATA_DIR'] + '/bp-acpas/quanbp'
    # args.data_dir = dotenv_config['DATA_DIR'] + '/bp-pm2s/multbp'
    # args.data_dir = dotenv_config['DATA_DIR'] + '/bp-pm2s-plus/multbp_plus'
    args.data_dir = dotenv_config['DATA_DIR'] + '/features'
    args.device = 'mps'

    args.nepoch = 1000

    # args.resume_wandb_id = '1bk82wku'
    # args.resume_ckpt = '/Users/kurono/Documents/code/mbt+/output/debug/bpbeat/last.ckpt'
    train(args, use_wandb=False)


if __name__ == "__main__":
    main()
    # debug_main()
