"""
Author: Lynn Ye
Created on: 2026/3/16
Brief: 
"""
import inspect
import os

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks import TQDMProgressBar
import torch


def get_state_dict(args):
    checkpoint = torch.load(args.model_state_dict_path, map_location=torch.device(args.device))
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_key = k.replace("model.", "")  # adjust prefix as needed
        new_key = new_key.replace("phase_head.", "tatum_head.")  # adjust prefix as needed
        new_state_dict[new_key] = v
    return new_state_dict


def get_state_dict_p(model_state_dict_path, device='cpu'):
    checkpoint = torch.load(model_state_dict_path, map_location=torch.device(device))
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_key = k.replace("model.", "")  # adjust prefix as needed
        new_key = new_key.replace("phase_head.", "tatum_head.")  # adjust prefix as needed
        new_state_dict[new_key] = v
    return new_state_dict


class LoggingModelCheckpoint(ModelCheckpoint):

    def _save_checkpoint(self, trainer, filepath):
        super()._save_checkpoint(trainer, filepath)
        # cllog.info(f"[Checkpoint] saved to {filepath} (epoch={trainer.current_epoch})")

    def on_train_end(self, trainer, pl_module):
        filepath = os.path.join(self.dirpath, "last.ckpt")
        trainer.save_checkpoint(filepath)


def configure_callbacks(*, save_dir, prefix='', monitor='val_loss', mode='min'):
    # TODO: for models with large epoch, configure ckpt callback differently
    name = f"{prefix}-{{epoch}}-{{val_loss:.4f}}-{{{monitor.replace('/', '_')}:.4f}}"
    checkpoint_callback = LoggingModelCheckpoint(
        monitor=monitor,
        mode=mode,
        save_top_k=3,
        save_last=True,
        filename=name,
        dirpath=save_dir,
        # every_n_train_steps=100,  # default: save whenever a new top model is found
        every_n_epochs=20,
    )
    # earlystop_callback = pl.callbacks.EarlyStopping(
    #     monitor=monitor,
    #     patience=200,
    #     mode=mode,
    # )
    return [checkpoint_callback, TQDMProgressBar(refresh_rate=20)]


def parse_config_param(config_dict, constr):
    sig = inspect.signature(constr.__init__)
    allowed_keys = [p for p in sig.parameters if p != "self"]
    filtered_config = {k: v for k, v in config_dict.items() if k in allowed_keys}
    return filtered_config


def get_dynamic_batches(noteseqs, max_note_count_diff=300, max_batch_size=64):
    """
    Groups sequences into batches where the length difference
    between the longest and shortest is <= max_delta.
    """
    # 1. Sort by length (descending)
    noteseqs.sort(key=lambda x: len(x[1]), reverse=True)

    batches = []
    current_batch = []

    for item in noteseqs:
        if not current_batch:
            current_batch.append(item)
            continue

        # The first item in current_batch is the longest (due to sorting)
        longest_len = len(current_batch[0][1])
        current_len = len(item[1])

        # Check constraints
        if (longest_len - current_len <= max_note_count_diff) and (len(current_batch) < max_batch_size):
            current_batch.append(item)
        else:
            # Yield this batch and start a new one
            batches.append(current_batch)
            current_batch = [item]

    if current_batch:
        batches.append(current_batch)

    return batches


def main():
    print("Hello, world!")


if __name__ == "__main__":
    main()
