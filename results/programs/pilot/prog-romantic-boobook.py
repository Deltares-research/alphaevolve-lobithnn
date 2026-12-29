"""Seed program: 48-hour Rhine discharge forecast at Lobith (PyTorch).

PyTorch port of MODEL_lobithQ + training recipe from
reference/tf_original/LobithNN_model_train_test_pipeline.ipynb:
  LSTM(256) -> Dropout(0.1) -> Dense(48), MSE loss, Adam (clipnorm 1.0),
  piecewise LR 1e-3 / 5e-4 / 1e-4 (epochs 0-9 / 10-19 / 20+), batch 256.
The notebook trained for a fixed 30 epochs, which calibration showed is
undertrained; this seed trains up to 100 epochs with early stopping
(patience 15) so the baseline is a properly trained model.

Only the code inside the EVOLVE block is evolved. Training, early stopping,
data handling and scoring are done by the frozen harness.py (read it for the
exact contract). Inputs are standardised (scaler fitted on the training
period); input tensor x has shape (batch, 240, 7) with feature order
[wesel_h, dusseldorf_h, koln_h, andernach_h, koblenz_h, kaub_h, lobith_q]
(index 6 = scaled lobith_q, last row = most recent hour). The model must
return the scaled lobith_q for the next 48 hours, shape (batch, 48).
"""

import torch
from torch import nn

# ORIGIN: reference/tf_original/LobithNN_model_train_test_pipeline.ipynb::MODEL_lobithQ
# ORIGIN: reference/tf_original/LobithNN_model_train_test_pipeline.ipynb::lr_schedule+callbacks+fit
# EVOLVE-BLOCK-START
# Contract (keep names and signatures):
#   build_model(lookback, horizon, n_features) -> nn.Module mapping
#       (B, lookback, n_features) float32 -> (B, horizon)
#   get_training_config() -> dict (batch_size, max_epochs, patience, grad_clip,
#       scheduler_step "epoch"|"batch", plus any keys you use yourself)
#   configure_optimizer(model, cfg) -> (optimizer, scheduler or None)
#   loss_fn(pred, target) -> scalar tensor (both scaled, shape (B, horizon))
# The harness caps max_epochs at 100 and patience at 15, early-stops on
# validation MAE (m3/s), restores the best weights, and enforces a wall-clock
# budget. GPU has 4 GB memory.


class KinematicWaveLagSampler(nn.Module):
  """Differentiable sub-hour lag sampler modeling state-dependent flood wave celerity."""

  def __init__(self, lookback: int, horizon: int, n_features: int, n_rays: int = 4):
    super().__init__()
    self.lookback = lookback
    self.horizon = horizon
    self.n_features = n_features
    self.n_rays = n_rays

    # Base lag per feature, ray, and horizon step (initialized across plausible travel times)
    init_lags = torch.linspace(-0.8, 0.95, horizon).view(1, 1, horizon).repeat(n_features, n_rays, 1)
    self.base_lag = nn.Parameter(init_lags)

    # State-dependent celerity modulation: higher water = faster wave = shorter lag
    self.state_mod = nn.Sequential(
        nn.Linear(n_features * 3, 64),
        nn.GELU(),
        nn.Linear(64, n_features * n_rays * horizon),
    )
    nn.init.zeros_(self.state_mod[-1].weight)
    nn.init.zeros_(self.state_mod[-1].bias)

  def forward(self, x: torch.Tensor, state_summary: torch.Tensor) -> torch.Tensor:
    # x: (B, L, C), state_summary: (B, 3*C)
    B, L, C = x.shape
    mod = 0.25 * torch.tanh(self.state_mod(state_summary)).view(B, C, self.n_rays, self.horizon)
    # sample_t in [-1, 1], where +1 is the most recent step (L-1) and -1 is step 0
    sample_t = torch.clamp(self.base_lag.unsqueeze(0) + mod, -1.0, 1.0)

    # Prepare for 2D grid_sample over (L, 1): input (B*C, 1, 1, L)
    x_4d = x.permute(0, 2, 1).contiguous().view(B * C, 1, 1, L)
    grid_x = sample_t.view(B * C, self.n_rays, self.horizon, 1)
    grid_y = torch.zeros_like(grid_x)
    grid = torch.cat([grid_x, grid_y], dim=-1)  # (B*C, n_rays, horizon, 2)

    sampled = torch.nn.functional.grid_sample(
        x_4d, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    # sampled: (B*C, 1, n_rays, horizon) -> (B, horizon, C * n_rays)
    return sampled.view(B, C, self.n_rays, self.horizon).permute(0, 3, 1, 2).reshape(B, self.horizon, C * self.n_rays)


class KinematicRhineNet(nn.Module):
  """Hybrid Kinematic-Advection + Multi-Scale Derivative GRU with Persistence Anchor."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 192):
    super().__init__()
    self.lookback = lookback
    self.horizon = horizon
    self.n_features = n_features

    # Multi-scale temporal differences enrich the input (raw + d1 + d3 + d6 + d24)
    in_channels = n_features * 5
    self.input_proj = nn.Sequential(
        nn.Linear(in_channels, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
    )

    self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.15)
    self.attn_weights = nn.Linear(hidden, 1)

    # Kinematic wave continuous lag sampler on raw + 6h difference
    self.lag_sampler = KinematicWaveLagSampler(lookback, horizon, n_features * 2, n_rays=3)

    # Horizon-wise decoder combining global context + lead-time-specific advected signals
    per_h_dim = (n_features * 2) * 3
    self.horizon_mlp = nn.Sequential(
        nn.Linear(hidden * 2 + per_h_dim + n_features * 3, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, 2),  # [direct_residual, step_increment]
    )

    # Learnable blend between direct residual and cumulative increment per lead time
    self.blend_logit = nn.Parameter(torch.linspace(-1.0, 1.0, horizon))

  def _diff(self, x: torch.Tensor, k: int) -> torch.Tensor:
    pad = x[:, :k, :]
    return torch.cat([pad, x[:, k:, :] - x[:, :-k, :]], dim=1) - torch.cat([pad, torch.zeros_like(x[:, k:, :])], dim=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Exact persistence anchor: last observed Lobith discharge (feature index 6)
    last_lobith = x[:, -1:, 6]  # (B, 1)

    # Multi-scale finite differences (velocity / acceleration at 1h, 3h, 6h, 24h)
    d1 = x - torch.cat([x[:, :1, :], x[:, :-1, :]], dim=1)
    d3 = x - torch.cat([x[:, :3, :], x[:, :-3, :]], dim=1)
    d6 = x - torch.cat([x[:, :6, :], x[:, :-6, :]], dim=1)
    d24 = x - torch.cat([x[:, :24, :], x[:, :-24, :]], dim=1)

    feats = torch.cat([x, d1, d3, d6, d24], dim=-1)
    h_seq = self.input_proj(feats)
    gru_out, h_n = self.gru(h_seq)

    # Temporal attention pooling over the 240h sequence + final hidden state
    attn = torch.softmax(self.attn_weights(gru_out), dim=1)
    ctx_attn = torch.sum(attn * gru_out, dim=1)
    ctx = torch.cat([h_n[-1], ctx_attn], dim=-1)  # (B, 2*hidden)

    # State summary for kinematic celerity (current level, 6h change, 24h mean)
    state_summary = torch.cat([x[:, -1, :], d6[:, -1, :], x[:, -24:, :].mean(dim=1)], dim=-1)
    x_and_d6 = torch.cat([x, d6], dim=-1)
    advected = self.lag_sampler(x_and_d6, torch.cat([state_summary, state_summary], dim=-1))  # (B, H, per_h_dim)

    # Broadcast context across horizon and decode
    ctx_exp = torch.cat([ctx, state_summary], dim=-1).unsqueeze(1).expand(-1, self.horizon, -1)
    dec_in = torch.cat([ctx_exp, advected], dim=-1)
    out = self.horizon_mlp(dec_in)  # (B, H, 2)

    direct_res = out[:, :, 0]
    cum_inc = torch.cumsum(out[:, :, 1] * 0.1, dim=1)
    w = torch.sigmoid(self.blend_logit).unsqueeze(0)

    return last_lobith + w * direct_res + (1.0 - w) * cum_inc


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return KinematicRhineNet(lookback, horizon, n_features)


def get_training_config() -> dict:
  return {
      "batch_size": 256,
      "max_epochs": 100,
      "patience": 15,
      "grad_clip": 1.0,
      "scheduler_step": "epoch",
  }


def configure_optimizer(model: nn.Module, cfg: dict):
  optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=cfg["max_epochs"], eta_min=5e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  # 1. Smooth L1 with tiny beta closely approximates exact MAE while staying smooth at 0
  mae_loss = torch.nn.functional.smooth_l1_loss(pred, target, beta=0.02)

  # 2. Batch-level bias guardrail: penalize systematic mean bias per lead time
  lead_bias = torch.abs(torch.mean(pred - target, dim=0))
  bias_penalty = torch.mean(torch.relu(lead_bias - 0.005))

  # 3. Trajectory velocity loss: match hourly changes to sharpen hydrograph peaks & timing
  pred_diff = pred[:, 1:] - pred[:, :-1]
  target_diff = target[:, 1:] - target[:, :-1]
  diff_loss = torch.nn.functional.smooth_l1_loss(pred_diff, target_diff, beta=0.01)

  return mae_loss + 0.25 * bias_penalty + 0.35 * diff_loss


# EVOLVE-BLOCK-END
