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
  """Pre-Norm Residual MLP block with SwiGLU-style gating for feature mixing."""

  def __init__(self, dim: int, dropout: float = 0.15):
    super().__init__()
    self.norm = nn.LayerNorm(dim)
    self.fc1 = nn.Linear(dim, dim * 2)
    self.drop1 = nn.Dropout(dropout)
    self.fc2 = nn.Linear(dim, dim)
    self.drop2 = nn.Dropout(dropout)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    u, v = self.fc1(self.norm(x)).chunk(2, dim=-1)
    h = self.drop1(torch.nn.functional.silu(u) * v)
    return x + self.drop2(self.fc2(h))


class SpatioTemporalTuckerBranch(nn.Module):
  """Factorized mode-1 (temporal) and mode-2 (spatial) tensor mixer + Tucker core."""

  def __init__(self, steps: int, n_features: int, rank_t: int = 24, rank_f: int = 16, dropout: float = 0.1):
    super().__init__()
    self.spatial_lift = nn.Linear(n_features * 2, rank_f)
    self.temp_Gate = nn.Sequential(
        nn.Linear(steps, steps),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(steps, rank_t),
    )
    self.spatial_mix = nn.Sequential(
        nn.LayerNorm(rank_f),
        nn.Linear(rank_f, rank_f),
        nn.GELU(),
        nn.Dropout(dropout),
    )
    self.out_dim = rank_t * rank_f

  def forward(self, x_recent: torch.Tensor) -> torch.Tensor:
    # x_recent: (B, T, F) relative to last step
    B, T, F = x_recent.shape
    dx = torch.cat([x_recent[:, :1, :] * 0.0, x_recent[:, 1:, :] - x_recent[:, :-1, :]], dim=1)
    # Mode-2 (spatial/feature) factor projection: (B, T, 2F) -> (B, T, rank_f)
    h = self.spatial_lift(torch.cat([x_recent, dx], dim=-1))
    h = h + self.spatial_mix(h)
    # Mode-1 (temporal) factor projection: (B, rank_f, T) -> (B, rank_f, rank_t)
    core = self.temp_Gate(h.transpose(1, 2))
    return core.reshape(B, -1)


class DirectMultiScaleHydroMLP(nn.Module):
  """Ultra-fast persistence-anchored multi-scale direct projection and residual MLP."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 384, dropout: float = 0.15):
    super().__init__()
    self.recent_steps = min(72, lookback)
    self.pool_stride = 6
    self.coarse_steps = lookback // self.pool_stride
    self.diff_lags = (1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48)

    self.tucker_branch = SpatioTemporalTuckerBranch(
        steps=self.recent_steps, n_features=n_features, rank_t=20, rank_f=16, dropout=dropout
    )

    state_dim = 3 * n_features + (n_features - 1)
    in_dim = (
        self.recent_steps * n_features
        + self.coarse_steps * n_features
        + len(self.diff_lags) * n_features
        + state_dim
    )

    self.linear_skip = nn.Linear(in_dim, horizon)
    nn.init.zeros_(self.linear_skip.weight)
    nn.init.zeros_(self.linear_skip.bias)

    # Low-rank CP Bilinear Tensor Decomposition:
    # Captures regime-dependent wave speed via (U^T feats) * (V^T state) -> W -> horizon
    cp_rank = 64
    self.cp_u = nn.Linear(in_dim, cp_rank, bias=False)
    self.cp_v = nn.Linear(state_dim, cp_rank)
    self.cp_w = nn.Linear(cp_rank, horizon, bias=False)
    nn.init.zeros_(self.cp_w.weight)

    total_dim = in_dim + self.tucker_branch.out_dim
    self.backbone = nn.Sequential(
        nn.Linear(total_dim, hidden),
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

    # 1. Hourly flood-wave trajectory over last 72h relative to current level
    x_recent_rel = x[:, -self.recent_steps :, :] - last
    recent = x_recent_rel.reshape(B, -1)
    tucker_feats = self.tucker_branch(x_recent_rel)

    # 2. Coarse 6h-averaged 240h trajectory capturing recession and baseflow
    coarse = (
        x[:, : self.coarse_steps * self.pool_stride, :]
        .view(B, self.coarse_steps, self.pool_stride, F)
        .mean(dim=2)
        - last
    ).reshape(B, -1)

    # 3. Multi-scale instantaneous velocities, accelerations, level, and spatial slopes
    diffs = [(x[:, -1, :] - x[:, -k, :]) / float(k) for k in self.diff_lags]
    accel_fast = (x[:, -1, :] - 2.0 * x[:, -4, :] + x[:, -7, :]) / 9.0
    accel_slow = (x[:, -1, :] - 2.0 * x[:, -13, :] + x[:, -25, :]) / 144.0
    spatial = x[:, -1, :-1] - x[:, -1, 1:]

    state = torch.cat([x[:, -1, :], accel_fast, accel_slow, spatial], dim=-1)
    feats = torch.cat([recent, coarse, *diffs, state], dim=-1)

    # Low-rank CP bilinear interaction between trajectory and flow regime state
    cp_out = self.cp_w(self.cp_u(feats) * torch.tanh(self.cp_v(state)))
    full_feats = torch.cat([feats, tucker_feats], dim=-1)

    return q_last + self.linear_skip(feats) + cp_out + self.backbone(full_feats)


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
  # Decouple weight decay: regularize 2D tensor/matrix factors, exempt 1D biases & norms
  decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
  nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
  optimizer = torch.optim.AdamW(
      [
          {"params": decay_params, "weight_decay": 1e-3},
          {"params": nodecay_params, "weight_decay": 0.0},
      ],
      lr=1e-3,
  )
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=cfg["max_epochs"], eta_min=1e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  mae_surrogate = torch.nn.functional.smooth_l1_loss(pred, target, beta=0.012)
  # First-order finite difference (velocity matching)
  slope_loss = torch.nn.functional.smooth_l1_loss(
      pred[:, 1:] - pred[:, :-1], target[:, 1:] - target[:, :-1], beta=0.008
  )
  # Second-order finite difference (flood-peak curvature matching)
  curv_pred = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
  curv_targ = target[:, 2:] - 2.0 * target[:, 1:-1] + target[:, :-2]
  curv_loss = torch.nn.functional.smooth_l1_loss(curv_pred, curv_targ, beta=0.005)
  return mae_surrogate + 0.25 * slope_loss + 0.1 * curv_loss


# EVOLVE-BLOCK-END
