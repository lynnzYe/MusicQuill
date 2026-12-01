"""Training module for the published MidiBeatSS checkpoint."""
import math
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from mq.config import model_config
from mq.model.onlinembt import MidiBeatSS
from mq.util.model import parse_config_param

class BeatSSModule(pl.LightningModule):
    def __init__(self, config_name='beat_ss_db'):
        super().__init__()
        self.config_name = config_name
        self.config = model_config[config_name]
        self.scheduler_type = self.config.get('scheduler_type', 'linear')
        self.smoothing = self.config.get('smoothing', 0.05)
        schedules = {'linear': self.linear_decay, 'exp': self.exp_decay,
                     'sigmoid': self.sigmoid_decay, 'constant': self.constant_p}
        if self.scheduler_type not in schedules:
            raise ValueError(f'Unknown scheduler type: {self.scheduler_type}')
        self.schedule_p = schedules[self.scheduler_type]
        self.model = torch.jit.script(MidiBeatSS(**parse_config_param(self.config, MidiBeatSS)))

    def forward(self, x, schedule_p=1.0):
        return self.model(x, schedule_p=schedule_p)

    def linear_decay(self): return max(0.0, 1.0 - self.current_epoch / self.trainer.max_epochs)
    def exp_decay(self): return math.exp(-0.05 * self.current_epoch * self.smoothing)
    def sigmoid_decay(self):
        return 1 / (1 + math.exp(self.smoothing * (self.current_epoch - self.trainer.max_epochs / 8)))
    def constant_p(self): return 1.0

    def configure_optimizers(self):
        return [torch.optim.AdamW(self.parameters(), lr=float(self.config.get('learning_rate', 3e-4)),
                                  betas=(0.8, 0.8), eps=1e-4)]

    def _loss(self, features, labels, schedule_p):
        beat_logits, downbeat_logits, _ = self(features, schedule_p=schedule_p)
        mask = (features[..., 0] != 88).float()
        beat_loss = F.binary_cross_entropy_with_logits(beat_logits, labels[0], reduction='none')
        beat_loss = (beat_loss * mask).sum() / mask.sum()
        downbeat_loss = F.binary_cross_entropy_with_logits(downbeat_logits, labels[1], reduction='none')
        downbeat_loss = (downbeat_loss * mask).sum() / mask.sum()
        return beat_loss + downbeat_loss, beat_loss, downbeat_loss, beat_logits, downbeat_logits, mask

    def training_step(self, batch, batch_idx):
        features, labels = batch
        schedule_p = self.schedule_p()
        loss, beat_loss, downbeat_loss, _, _, _ = self._loss(features, labels, schedule_p)
        self.log_dict({'train_loss': loss, 'train_loss_b': beat_loss,
                       'train_loss_db': downbeat_loss, 'schedule_p': schedule_p},
                      prog_bar=True, logger=True, on_step=False, on_epoch=True)
        return {'loss': loss}

    def validation_step(self, batch, batch_idx):
        features, labels = batch
        loss, beat_loss, downbeat_loss, beat_logits, downbeat_logits, mask = self._loss(features, labels, self.schedule_p())
        lengths = mask.sum(dim=1).long()
        metrics = {}
        for name, logits, targets in (('b', beat_logits, labels[0]), ('db', downbeat_logits, labels[1])):
            predictions = torch.cat([torch.round(torch.sigmoid(logits[i, -lengths[i]:])) for i in range(len(features))]).detach().cpu().numpy()
            truth = torch.cat([targets[i, -lengths[i].item():] for i in range(len(features))]).detach().cpu().numpy()
            metrics.update({f'val_acc_{name}': accuracy_score(truth, predictions),
                            f'val_prec_{name}': precision_score(truth, predictions, zero_division=0),
                            f'val_rec_{name}': recall_score(truth, predictions, zero_division=0),
                            f'val_f_{name}': f1_score(truth, predictions, zero_division=0)})
        self.log_dict({'val_loss': loss, 'val_loss_b': beat_loss, 'val_loss_db': downbeat_loss,
                       'val_f_b': metrics['val_f_b'], 'val_f_db': metrics['val_f_db']},
                      prog_bar=True, logger=True, on_step=False, on_epoch=True)
        return {'val_loss': loss, 'logs': metrics}
