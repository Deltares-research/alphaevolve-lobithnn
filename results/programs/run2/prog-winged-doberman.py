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


class LobithModel(nn.Module):
  """Hydro-Kinematic Relativistic Time-Warp & Soliton Dispersion Engine."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 192, dropout: float = 0.15):
    super().__init__()
    self.lookback = lookback
    self.horizon = horizon
    self.n_features = n_features

    # 1. Hysteretic Rating-Curve Encoder: maps raw + multi-scale velocity/acceleration
    #    features (7 * 5 = 35 channels) into latent hydro-states
    in_dim = n_features * 5
    self.hysteresis_proj = nn.Sequential(
        nn.Linear(in_dim, 64),
        nn.GELU(),
        nn.Linear(64, n_features * 2),  # 2 latent channels per station (level & loop-hysteresis)
    )

    # 2. Prior baseline travel lags (in hours) from the 7 stations to Lobith:
    #    [wesel, dusseldorf, koln, andernach, koblenz, kaub, lobith]
    init_lags = torch.tensor([6.0, 14.0, 22.0, 30.0, 36.0, 46.0, 0.0], dtype=torch.float32)
    self.register_buffer("base_lags", init_lags.view(1, 1, n_features))

    # Learnable station-specific lag adjustment and celerity modulation (flood waves travel faster!)
    self.lag_offset = nn.Parameter(torch.zeros(1, 1, n_features))
    self.celerity_net = nn.Sequential(
        nn.Linear(n_features * 3, 64),
        nn.GELU(),
        nn.Linear(64, horizon * n_features),
    )

    # Register forecast horizon grid [1, 2, ..., 48]
    h_grid = torch.arange(1, horizon + 1, dtype=torch.float32).view(1, horizon, 1)
    self.register_buffer("h_grid", h_grid)

    # 3. Recurrent State Encoder over recent 120 hours of rich kinematic features
    self.gru = nn.GRU(
        in_dim + n_features * 2, hidden, num_layers=2, batch_first=True, dropout=dropout
    )

    # 4. Global context + recent window projector to horizon embeddings
    recent_steps = 16
    context_dim = hidden * 2 + recent_steps * n_features
    self.context_to_horizon = nn.Sequential(
        nn.Linear(context_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon * 32),
    )

    # 5. Soliton Dispersion Horizon Refiner: processes per-lead-time warped wave arrivals
    #    Per lead time h, we have: 32 (context) + n_features * 4 (warped signals & diffs) + 2 (Taylor prior)
    horizon_in_dim = 32 + n_features * 4 + 2
    self.horizon_conv = nn.Sequential(
        nn.Conv1d(horizon_in_dim, 96, kernel_size=5, padding=2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Conv1d(96, 64, kernel_size=5, padding=2),
        nn.GELU(),
        nn.Conv1d(64, 1, kernel_size=3, padding=1),
    )

    # Learnable damped inertial extrapolation weights for short-lead precision
    self.inertia_decay = nn.Parameter(torch.linspace(0.95, 0.15, horizon))
    self.accel_decay = nn.Parameter(torch.linspace(0.30, 0.00, horizon))

  def _differentiable_time_warp(self, seq: torch.Tensor, sample_indices: torch.Tensor) -> torch.Tensor:
    """Continuous-time 1D linear interpolation across the lookback dimension per station group.
    seq: (B, T, K * F), sample_indices: (B, H, F) in [0, T - 1]
    returns: (B, H, K * F)
    """
    B, T, C = seq.shape
    F = self.n_features
    K = C // F
    H = sample_indices.shape[1]

    seq_reshaped = seq.view(B, T, K, F)
    idx_clamped = torch.clamp(sample_indices, 0.0, float(T - 1.0001))
    idx_floor = torch.floor(idx_clamped).long()
    idx_ceil = torch.clamp(idx_floor + 1, max=T - 1)
    frac = (idx_clamped - idx_floor.float()).unsqueeze(2)  # (B, H, 1, F)

    expand_floor = idx_floor.unsqueeze(2).expand(B, H, K, F)
    expand_ceil = idx_ceil.unsqueeze(2).expand(B, H, K, F)

    val_floor = torch.gather(seq_reshaped, dim=1, index=expand_floor)
    val_ceil = torch.gather(seq_reshaped, dim=1, index=expand_ceil)

    warped = val_floor + frac * (val_ceil - val_floor)
    return warped.reshape(B, H, C)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    B, T, F = x.shape
    last_q = x[:, -1:, 6]  # (B, 1)

    # Multi-scale finite differences (velocity & acceleration of water levels)
    diff1 = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
    diff3 = torch.cat([torch.zeros_like(x[:, :3]), x[:, 3:] - x[:, :-3]], dim=1) / 3.0
    diff6 = torch.cat([torch.zeros_like(x[:, :6]), x[:, 6:] - x[:, :-6]], dim=1) / 6.0
    diff24 = torch.cat([torch.zeros_like(x[:, :24]), x[:, 24:] - x[:, :-24]], dim=1) / 24.0
    accel = diff1 - diff6  # Curvature / loop rating hysteresis indicator

    raw_kinematic = torch.cat([x, diff1, diff3, diff6, diff24], dim=-1)  # (B, T, 35)
    hysteretic_q = self.hysteresis_proj(raw_kinematic)  # (B, T, 14)

    # Estimate dynamic wave celerity from current river state (level, slope, curvature)
    current_state = torch.cat([x[:, -1, :], diff3[:, -1, :], accel[:, -1, :]], dim=-1)  # (B, 21)
    celerity_shift = 12.0 * torch.tanh(
        self.celerity_net(current_state).view(B, self.horizon, F)
    )

    # Compute retarded lookback time index for each (horizon h, station s):
    # t_retarded = (T - 1) + h - tau_s(Q)
    effective_lag = F_relu_lag = torch.nn.functional.softplus(self.base_lags + self.lag_offset)
    retarded_idx = (T - 1.0) + (self.h_grid - effective_lag + celerity_shift)  # (B, H, F)

    # Gather retarded signals at the exact arrival time of the kinematic wave
    warp_source = torch.cat([x, diff3, hysteretic_q], dim=-1)  # (B, T, 4 * F)
    warped_waves = self._differentiable_time_warp(warp_source, retarded_idx)  # (B, H, 28)

    # Global GRU encoding over the last 120 hours
    full_seq = torch.cat([raw_kinematic, hysteretic_q], dim=-1)
    _, h_n = self.gru(full_seq[:, -120:, :])  # (2, B, hidden)

    recent_flat = x[:, -16:, :].reshape(B, -1)
    global_ctx = torch.cat([h_n[0], h_n[1], recent_flat], dim=-1)
    horizon_ctx = self.context_to_horizon(global_ctx).view(B, self.horizon, 32)

    # Short-term damped kinematic Taylor baseline for Lobith discharge
    q_vel1 = diff1[:, -1:, 6]  # (B, 1)
    q_vel3 = diff3[:, -1:, 6]  # (B, 1)
    q_acc = q_vel1 - q_vel3
    taylor_vel = q_vel3 * torch.cumsum(torch.clamp(self.inertia_decay, 0.0, 1.0), dim=0).unsqueeze(0)
    taylor_acc = q_acc * torch.cumsum(self.accel_decay, dim=0).unsqueeze(0)
    taylor_prior = torch.stack([taylor_vel, taylor_acc], dim=-1)  # (B, H, 2)

    # Fuse horizon context, warped upstream waves, and Taylor prior along the 48h timeline
    horizon_features = torch.cat([horizon_ctx, warped_waves, taylor_prior], dim=-1)  # (B, H, 62)
    horizon_features = horizon_features.transpose(1, 2)  # (B, 62, H)

    delta_correction = self.horizon_conv(horizon_features).squeeze(1)  # (B, H)
    return last_q + taylor_vel + delta_correction


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return LobithModel(lookback, horizon, n_features)


def get_training_config() -> dict:
  return {
      "batch_size": 256,
      "max_epochs": 100,
      "patience": 15,
      "grad_clip": 1.0,  # Keras Adam(clipnorm=1.0) in the tryout seed
      "scheduler_step": "epoch",
  }


def configure_optimizer(model: nn.Module, cfg: dict):
  optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-4)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  # 1. Primary objective: point-wise MAE across all 48 lead times
  mae = torch.mean(torch.abs(pred - target))

  # 2. Guardrail alignment: batch-level mean absolute bias penalty per lead time
  bias_penalty = torch.mean(torch.abs(torch.mean(pred - target, dim=0)))

  # 3. Hydrograph Continuity Loss: match 1st-order velocity and 2nd-order curvature along the horizon
  pred_diff1 = pred[:, 1:] - pred[:, :-1]
  targ_diff1 = target[:, 1:] - target[:, :-1]
  vel_mae = torch.mean(torch.abs(pred_diff1 - targ_diff1))

  pred_diff2 = pred_diff1[:, 1:] - pred_diff1[:, :-1]
  targ_diff2 = targ_diff1[:, 1:] - targ_diff1[:, :-1]
  acc_mae = torch.mean(torch.abs(pred_diff2 - targ_diff2))

  return mae + 0.08 * bias_penalty + 0.20 * vel_mae + 0.10 * acc_mae


# EVOLVE-BLOCK-END
