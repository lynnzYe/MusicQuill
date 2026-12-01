"""
Author: Lynn Ye
Created on: 2025/3/16
Brief: entry script for training online inference (LSTM) and offline refinement (BPTransformer)
- configure and pass in model setting in model_config.yaml
"""
import argparse
import json
import logging
import warnings
from pathlib import Path

from mq.config import model_config, parse_config_field
from mq.util.logger import cllog
warnings.filterwarnings('ignore')


#####################################################
# Route model types to different modules / monitors #
#####################################################
SUPPORTED_MODEL_TYPES = {'tflm', 'onlinembt'}

MODEL_MONITOR = {
    'tflm': 'val_acc',
    'onlinembt': 'val_f_b',
}

MODE_MONITOR = {
    'tflm': 'max',
    'onlinembt': 'max',
}


def create_train_module(config_name, model_type):
    if model_type == 'tflm':
        from mq.trainmodule.seq2seq_module import BPTransformerModule
        return BPTransformerModule(config_name=config_name)
    if model_type == 'onlinembt':
        from mq.trainmodule.lstm_module import BeatSSModule
        return BeatSSModule(config_name=config_name)
    raise ValueError(f'Unsupported model type: {model_type}')


def sanity_checks(args):
    assert args.config_name in model_config.keys(), 'provide a model config in model_config.yaml'
    assert 'type' in model_config[args.config_name].keys(), 'require model type to route train/data module'
    model_type = model_config[args.config_name]['type']
    assert model_type in SUPPORTED_MODEL_TYPES, (
            'plz route ' + model_type + " to proper train/data module (also monitors if applicable)")


def train(args, use_wandb=None):
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import WandbLogger, CSVLogger
    from mq.config import RD_SEED
    from mq.data.data_module import DataModule
    from mq.util.model import configure_callbacks

    pl.seed_everything(RD_SEED)
    sanity_checks(args)
    use_wandb = use_wandb if use_wandb is not None else args.use_wandb
    train_dir = Path(args.train_dir)
    train_dir.mkdir(exist_ok=True, parents=True)

    # Data
    data_module = DataModule(args.data_dir, config_name=args.config_name)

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

    parser.add_argument('--train_dir', type=str, required=True, help='Workspace directory.')
    parser.add_argument('--resume_ckpt', type=str, help='Resume ckpt path.', default=None)
    parser.add_argument('--use_wandb', action=argparse.BooleanOptionalAction, default=True)  # or --no-use_wandb to skip
    parser.add_argument('--resume_wandb_id', type=str, help='Resume ckpt path.', default=None)
    parser.add_argument('--config_name', type=str, required=True,
                        help='Configuration name from model_config.yaml.')
    parser.add_argument('--data_dir', type=str, required=True, help='Prepared feature directory.')
    parser.add_argument('--nepoch', type=int, default=1000, help='Num epochs.')
    parser.add_argument('--eval_n_epoch', type=int, default=20, help='Eval per n epochs.')
    parser.add_argument('--name', type=str, default='', help='Custom name (short) to be displayed on wandb')
    parser.add_argument('--device', type=str, default='auto', help='Specify device (cpu, gpu, auto)')
    return parser


def main():
    parser = create_argparser()
    args = parser.parse_args()
    cllog.set_level(logging.INFO)
    if args.config_name not in model_config.keys():
        raise Exception(f"{args.config_name} config not found. Update config.yaml")

    train(args)


if __name__ == "__main__":
    main()
