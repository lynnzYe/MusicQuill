"""
Author: Lynn Ye
Created on: 2026/3/27
Brief:
"""

import warnings

from torch.optim.lr_scheduler import LambdaLR

from mq.config import OUT_DIR, parse_config_field, model_config
from mq.data.data_module import DataModule
from mq.util.logger import cllog
from mq.util.mapper import MODEL_CLS_MAP
from mq.util.model import parse_config_param
import math

warnings.filterwarnings('ignore')

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F


class BPTransformerModule(pl.LightningModule):
    def __init__(self, config_name=None):
        super().__init__()
        self.config_name = config_name
        model_key = parse_config_field(config_name=self.config_name, field='model', strict=True)
        model_constr = MODEL_CLS_MAP[model_key]
        filtered_config = parse_config_param(config_dict=model_config[self.config_name],
                                             constr=model_constr)
        self.model = model_constr(**filtered_config)
        # self.model = torch.compile(self.model)
        self.tokenizer = self.model.tokenizer
        self.mask_dec_prob = parse_config_field(config_name=self.config_name, field='mask_dec_prob',
                                                strict=False, default=0.0)
        self.pad_id = self.tokenizer.token_offset_map['pad']
        self.loss_transition_weight = parse_config_field(config_name=self.config_name,
                                                         field='loss_transition_weight',
                                                         strict=False, default=1.0)

        if self.mask_dec_prob > 0:
            assert 'mask' in self.tokenizer.token_offset_map.keys(), 'require mask token for corruption'

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=self.tokenizer.token_offset_map['pad'],
            label_smoothing=parse_config_field(config_name=self.config_name, field='label_smoothing', strict=False,
                                               default=0.0)
        )

    def forward(self, enc_input, dec_input, enc_mask=None, dec_mask=None):
        return self.model(enc_input, dec_input, enc_mask, dec_mask)

    def mask_labels(self, labels):
        assert 'mask' in self.tokenizer.token_offset_map.keys(), 'require mask vocab to mask'
        label_tokens = labels.clone()
        # 1. Grab odd indices (Tactus positions).
        # We stop early enough so that index + 1 (Tatum) never hits the last element (usually EOS)
        # Sequence layout: [BOS, Tac0, Tat0, Tac1, Tat1, ..., EOS, (PADs)]
        # We want to ensure the last possible Tac index we pick has a sibling index after it that isn't the end.
        tactus_indices = torch.arange(1, label_tokens.size(1) - 2, 2, device=label_tokens.device)
        special_ids = [self.tokenizer.token_offset_map[k] for k in ['eos', 'pad']]

        # 2. Identify real data (exclude EOS/PAD)
        is_data = ~torch.isin(label_tokens[:, tactus_indices],
                              torch.tensor(special_ids, device=label_tokens.device))

        # 3. Roll the dice for masking
        rand_roll = torch.rand(is_data.shape, device=label_tokens.device) < self.mask_dec_prob
        mask_tactus_bool = is_data & rand_roll
        full_mask = torch.zeros_like(label_tokens, dtype=torch.bool)
        full_mask[:, tactus_indices] = mask_tactus_bool
        full_mask[:, tactus_indices + 1] = mask_tactus_bool

        mask_token_id = self.tokenizer.token_offset_map['mask']
        label_tokens[full_mask] = mask_token_id
        return label_tokens

    def _shared_step(self, batch, stage):
        # features: [B, E_Len], labels: [B, D_Len]
        # dec_target is labels (with EOS)
        perf_tokens, label_tokens = batch

        # Shift for Teacher Forcing
        # dec_target: [Tactus_0, Tatum_0, ..., EOS] (keep a clean copy of gt)
        dec_target = label_tokens[:, 1:]

        # Apply masking if designated. dec_input:  [BOS, Tactus_0, Tatum_0, ...]
        if stage == 'train' and self.mask_dec_prob > 0:
            label_tokens = self.mask_labels(label_tokens)
        dec_input = label_tokens[:, :-1]

        # Create padding masks for SDPA (True means "keep", False means "mask")
        # Note: F.scaled_dot_product_attention mask logic: 0 or -inf
        enc_mask = (perf_tokens != self.tokenizer.token_offset_map['pad'])
        enc_mask = enc_mask.unsqueeze(1).unsqueeze(2)

        # Forward pass
        logits = self(perf_tokens, dec_input, enc_mask=enc_mask)  # [B, D_Len-1, Vocab]

        # Transition loss weighting
        shifted_target = torch.cat([dec_target[:, :2], dec_target[:, :-2]], dim=1)
        is_transition = (dec_target != shifted_target)
        weights = torch.ones_like(dec_target, dtype=torch.float)
        weights[is_transition] = self.loss_transition_weight

        # 1. Calculate Loss
        # Flatten for CrossEntropy: [B * Seq, Vocab] vs [B * Seq]
        raw_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            dec_target.reshape(-1),
            ignore_index=int(self.pad_id),
            reduction='none'
        )
        flat_weights = weights.reshape(-1)
        non_pad_mask = (dec_target != self.pad_id).reshape(-1)

        # Final mean loss over non-pad tokens
        loss = (raw_loss * flat_weights).sum() / (non_pad_mask.sum() + 1e-8)

        # 2. Metrics (Accuracy & Perplexity)
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            # Mask out padding for accuracy calculation
            non_pad_mask = (dec_target != self.tokenizer.token_offset_map['pad'])
            data_mask = non_pad_mask & (dec_target != self.tokenizer.token_offset_map['eos'])
            correct = (preds == dec_target) & non_pad_mask

            acc = correct.sum() / non_pad_mask.sum()
            ppl = torch.exp(loss)

            if 'tactum' in self.tokenizer.token_type_list:
                acc_tactus = 0
                acc_tatum = 0
            else:
                # --- Rhythmic Specific Logging ---
                # Even positions in dec_target (0, 2, 4...) are Tactus
                # Odd positions (1, 3, 5...) are Tatum
                # (Remember we shifted, so check your tokenizer's BOS placement)
                tactus_mask = data_mask.clone()
                tactus_mask[:, 1::2] = False  # Mask out Tatums -> Leaves 0, 2, 4 (Tactus)

                tatum_mask = data_mask.clone()
                tatum_mask[:, 0::2] = False  # Mask out Tactus -> Leaves 1, 3, 5 (Tatum)

                acc_tactus = (correct & tactus_mask).sum() / (tactus_mask.sum() + 1e-8)
                acc_tatum = (correct & tatum_mask).sum() / (tatum_mask.sum() + 1e-8)

        # Logging
        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=(stage == 'train'), on_epoch=True)
        self.log(f"{stage}_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_acc_tactus", acc_tactus, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_acc_tatum", acc_tatum, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_ppl", ppl, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    def configure_optimizers(self):
        lr = parse_config_field(config_name=self.config_name, field='learning_rate', default=3e-4)
        lr_max = parse_config_field(config_name=self.config_name, field='learning_rate', default=3e-4)
        use_cosine_decay = parse_config_field(config_name=self.config_name, field='cosine_decay', default=False)
        lr_min = parse_config_field(config_name=self.config_name, field='min_learning_rate', default=1e-6)
        weight_decay = parse_config_field(config_name=self.config_name, field='weight_decay', default=1e-2)
        # SOAP performed empirically better in one experiment. Default experiments all used AdamW.
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=lr,
            betas=(0.9, 0.95),  # Standard Transformer betas
            weight_decay=weight_decay
        )

        num_training_steps = int(self.trainer.estimated_stepping_batches)
        num_warmup_steps = 1000

        # Linear Warmup Schedule
        def lr_lambda(current_step):
            # Linear Warmup (Same for both modes)
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))

            if use_cosine_decay:
                # Cosine Decay Phase
                if current_step > num_training_steps:
                    return lr_min / lr_max

                progress = float(current_step - num_warmup_steps) / float(
                    max(1, num_training_steps - num_warmup_steps)
                )
                cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

                # Scale from 1.0 down to (lr_min / lr_max)
                return (lr_min / lr_max) + (1 - lr_min / lr_max) * cosine_decay
            else:
                # Flat Phase (Stay at max LR)
                return 1.0

        scheduler = LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")
