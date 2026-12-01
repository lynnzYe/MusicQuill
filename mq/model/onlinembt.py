"""Online beat/downbeat model used by the published checkpoint."""
from typing import List, Optional, Tuple
import torch
import torch.nn as nn

class LayerNormLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__(); self.hidden_size = hidden_size
        self.x2h = nn.Linear(input_size, 4 * hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size, bias=False)
        self.ln_x = nn.LayerNorm(4 * hidden_size); self.ln_h = nn.LayerNorm(4 * hidden_size)
        self.bias = nn.Parameter(torch.zeros(4 * hidden_size))
    def forward(self, x, hidden):
        h, c = hidden
        i, f, o, g = (self.ln_x(self.x2h(x)) + self.ln_h(self.h2h(h)) + self.bias).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c

class MidiBeatSS(nn.Module):
    """Teacher forcing with scheduled sampling."""
    def __init__(self, *, n_pitches=88, pitch_emb=32, dt_dim=1, vel_dim=1, hidden=128,
                 layers=2, linear_dim=128, use_velocity=False, use_pitch=True,
                 use_scheduled_sampling=False, ignore_bt_guidance=False,
                 predict_downbeat=False, use_layernorm=False, dropout=0.2):
        super().__init__()
        self.use_velocity = use_velocity; self.use_pitch = use_pitch
        self.use_scheduled_sampling = use_scheduled_sampling
        self.ignore_bt_guidance = ignore_bt_guidance; self.predict_downbeat = predict_downbeat
        self.hidden = hidden; self.layers = layers
        self.dt_embedder = (nn.Sequential(nn.Linear(1, dt_dim), nn.SiLU(), nn.Linear(dt_dim, dt_dim))
                            if dt_dim > 1 else nn.Identity())
        self.pitch_emb = nn.Embedding(n_pitches + 1, pitch_emb)
        input_dim = (pitch_emb if use_pitch else 0) + dt_dim + (vel_dim if use_velocity else 0) + (2 if use_scheduled_sampling else 0)
        self.input_linear = nn.Linear(input_dim, hidden)
        cell = LayerNormLSTMCell if use_layernorm else nn.LSTMCell
        self.cells = nn.ModuleList([cell(hidden, hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.beat_head = nn.Sequential(nn.Linear(hidden, linear_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(linear_dim, 1))
        if predict_downbeat:
            self.downbeat_head = nn.Sequential(nn.Linear(hidden, linear_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(linear_dim, 1))

    @torch.jit.ignore
    def _init_state(self, batch: int, device: torch.device) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        return ([torch.zeros(batch, self.hidden, device=device) for _ in range(self.layers)],
                [torch.zeros(batch, self.hidden, device=device) for _ in range(self.layers)])

    def forward_step(self, x_t: torch.Tensor, h: List[torch.Tensor], c: List[torch.Tensor]):
        for i, cell in enumerate(self.cells):
            h[i], c[i] = cell(x_t, (h[i], c[i])); x_t = self.drop(h[i])
        return x_t, (h, c)

    @torch.jit.export
    def forward(self, x: torch.Tensor, schedule_p: float = 1.0,
                hx: Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]] = None):
        batch, length, _ = x.shape
        h: List[torch.Tensor] = []; c: List[torch.Tensor] = []
        h, c = self._init_state(batch, x.device) if hx is None else hx
        previous_beat = torch.zeros(batch, device=x.device)
        previous_downbeat = torch.zeros(batch, device=x.device)
        beats: List[torch.Tensor] = []; downbeats: List[torch.Tensor] = []
        for t in range(length):
            pitch = x[:, t, 0].long(); dt = self.dt_embedder(x[:, t, 1].unsqueeze(-1))
            features: List[torch.Tensor] = [self.pitch_emb(pitch), dt] if self.use_pitch else [dt]
            if self.use_velocity: features.append(x[:, t, 2].unsqueeze(-1))
            if self.training and self.use_scheduled_sampling:
                teacher = torch.rand(batch, device=x.device) < schedule_p
                beat_input = previous_beat if self.ignore_bt_guidance else torch.where(teacher, x[:, t, 3], previous_beat)
                downbeat_input = torch.where(teacher, x[:, t, 4], previous_downbeat)
            else:
                beat_input, downbeat_input = x[:, t, 3], x[:, t, 4]
            if self.use_scheduled_sampling:
                features.extend([beat_input.unsqueeze(-1), downbeat_input.unsqueeze(-1)])
            out, (h, c) = self.forward_step(self.input_linear(torch.cat(features, dim=-1)), h, c)
            beat = self.beat_head(out).squeeze(-1); beats.append(beat)
            previous_beat = torch.round(torch.sigmoid(beat).detach())
            if self.predict_downbeat:
                downbeat = self.downbeat_head(out).squeeze(-1); downbeats.append(downbeat)
                previous_downbeat = torch.round(torch.sigmoid(downbeat).detach())
        beat_tensor = torch.stack(beats, dim=1)
        downbeat_tensor = torch.stack(downbeats, dim=1) if self.predict_downbeat else None
        return beat_tensor, downbeat_tensor, (h, c)
