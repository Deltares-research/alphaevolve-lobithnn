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


class ResidualMLPBlock(nn.Module):
  """Pre-Norm Residual MLP block for fast flat multi-scale feature mixing."""

  def __init__(self, dim: int, dropout: float = 0.15):
    super().__init__()
    self.block = nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(dim, dim),
        nn.Dropout(dropout),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.block(x)


class DirectMultiScaleHydroMLP(nn.Module):
  """Ultra-fast persistence-anchored multi-scale direct projection and residual MLP."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 384, dropout: float = 0.15):
    super().__init__()
    self.recent_steps = min(48, lookback)
    self.pool_stride = 6
    self.coarse_steps = lookback // self.pool_stride
    self.diff_lags = (1, 2, 3, 6, 12, 24, 48)

    in_dim = (
        self.recent_steps * n_features
        + self.coarse_steps * n_features
        + len(self.diff_lags) * n_features
        + 2 * n_features
        + (n_features - 1)
    )

    self.linear_skip = nn.Linear(in_dim, horizon)
    nn.init.zeros_(self.linear_skip.weight)
    nn.init.zeros_(self.linear_skip.bias)

    self.backbone = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        ResidualMLPBlock(hidden, dropout),
        ResidualMLPBlock(hidden, dropout),
        ResidualMLPBlock(hidden, dropout),
        nn.LayerNorm(hidden),
        nn.Linear(hidden, horizon),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    B, L, F = x.shape
    last = x[:, -1:, :]  # (B, 1, F)
    q_last = last[:, :, -1]  # (B, 1) persistence anchor

    # 1. Hourly flood-wave trajectory over last 48h relative to current level
    recent = (x[:, -self.recent_steps :, :] - last).reshape(B, -1)

    # 2. Coarse 6h-averaged 240h trajectory capturing recession and baseflow
    coarse = (
        x[:, : self.coarse_steps * self.pool_stride, :]
        .view(B, self.coarse_steps, self.pool_stride, F)
        .mean(dim=2)
        - last
    ).reshape(B, -1)

    # 3. Multi-scale instantaneous velocities, acceleration, level, and spatial slopes
    diffs = [(x[:, -1, :] - x[:, -k, :]) / float(k) for k in self.diff_lags]
    accel = (x[:, -1, :] - 2.0 * x[:, -4, :] + x[:, -7, :]) / 9.0
    spatial = x[:, -1, :-1] - x[:, -1, 1:]

    feats = torch.cat([recent, coarse, *diffs, accel, x[:, -1, :], spatial], dim=-1)
    return q_last + self.linear_skip(feats) + self.backbone(feats)


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return DirectMultiScaleHydroMLP(lookback, horizon, n_features, hidden=384, dropout=0.15)


def get_training_config() -> dict:
  return {
      "batch_size": 256,
      "max_epochs": 60,
      "patience": 15,
      "grad_clip": 1.0,
      "scheduler_step": "epoch",
  }


def configure_optimizer(model: nn.Module, cfg: dict):
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=cfg["max_epochs"], eta_min=1e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  mae_surrogate = torch.nn.functional.smooth_l1_loss(pred, target, beta=0.015)
  slope_loss = torch.nn.functional.smooth_l1_loss(
      pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1], beta=0.01
  )
  return mae_surrogate + 0.2 * slope_loss


# EVOLVE-BLOCK-END
