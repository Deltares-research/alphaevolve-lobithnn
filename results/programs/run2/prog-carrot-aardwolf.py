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


class CelerityWaveRouter(nn.Module):
  """Continuous-time differentiable delay line that warps upstream station histories
  according to flow-dependent wave celerity (travel time) for each forecast horizon."""

  def __init__(self, n_channels: int, horizon: int, hidden: int, window: int = 96):
    super().__init__()
    self.n_channels = n_channels
    self.horizon = horizon
    self.window = window

    # Base physical travel-time anchors (in hours lookback) initialized uniformly across window
    init_lags = torch.linspace(2.0, float(window - 4), horizon).unsqueeze(0).repeat(n_channels, 1)
    self.base_lags = nn.Parameter(init_lags)  # (C, H)

    # Predict flow-regime-dependent lag modulation and attenuation from the global state
    self.celerity_net = nn.Sequential(
        nn.Linear(hidden, hidden // 2),
        nn.GELU(),
        nn.Linear(hidden // 2, n_channels * horizon * 2),
    )

  def forward(self, signals: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    # signals: (B, W, C) where index W-1 is t=0 (most recent) and index 0 is t=-(W-1)
    # state: (B, hidden)
    B, W, C = signals.shape
    H = self.horizon

    mod = self.celerity_net(state).view(B, C, H, 2)
    lag_shift = torch.tanh(mod[..., 0]) * 18.0  # up to +-18 hours dynamic celerity shift
    attenuation = torch.sigmoid(mod[..., 1]) * 2.0  # wave amplification/damping factor

    # Continuous lookback lag in [0, W-1] hours before t=0
    lags = torch.clamp(self.base_lags.unsqueeze(0) + lag_shift, 0.0, float(W - 1.001))
    pos = (W - 1.0) - lags  # fractional index in [0, W-1]: (B, C, H)

    idx_floor = pos.long()
    idx_ceil = torch.clamp(idx_floor + 1, max=W - 1)
    weight_ceil = pos - idx_floor.float()

    sig_t = signals.transpose(1, 2)  # (B, C, W)
    val_floor = torch.gather(sig_t, 2, idx_floor)  # (B, C, H)
    val_ceil = torch.gather(sig_t, 2, idx_ceil)  # (B, C, H)

    warped = (val_floor * (1.0 - weight_ceil) + val_ceil * weight_ceil) * attenuation
    return warped.transpose(1, 2)  # (B, H, C)


class LobithModel(nn.Module):
  """Celerity-Warped Hydrodynamic Network combining continuous-lag wave routing,
  GRU state encoding, and kinematic velocity integration."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 192, dropout: float = 0.25):
    super().__init__()
    self.horizon = horizon
    self.window = 96

    # Features:
    # raw(7) + rel(7) + diff1,3,6,12,24(35) + spatial_slope(6) + quad_signed(7) = 62
    in_dim = n_features * 8 + (n_features - 1)
    self.gru = nn.GRU(
        in_dim, hidden, num_layers=2, batch_first=True, dropout=dropout
    )

    # Multi-scale smoothed relative signals + differences for continuous celerity routing (7*3 = 21 channels)
    wave_channels = n_features * 3
    self.wave_router = CelerityWaveRouter(wave_channels, horizon, hidden * 2, window=self.window)

    recent_steps = 24
    n_lags = 4  # -6, -12, -24, -48
    combined_dim = hidden * (2 + n_lags) + recent_steps * n_features * 2

    # Global context produces both direct delta and incremental velocity per horizon step
    self.global_head = nn.Sequential(
        nn.LayerNorm(combined_dim),
        nn.Dropout(dropout),
        nn.Linear(combined_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon * 2),
    )

    # Horizon-specific local refinement combining routed wave arrivals at each lead time h
    self.horizon_mixer = nn.Sequential(
        nn.LayerNorm(wave_channels + 2),
        nn.Linear(wave_channels + 2, 32),
        nn.GELU(),
        nn.Linear(32, 1),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (B, T, F) where F=7 and x[:, -1, 6] is the most recent lobith_q
    B = x.size(0)
    last_q = x[:, -1:, 6]  # (B, 1)
    x_rel = x - x[:, -1:, :]  # trajectory relative to current level at t=0

    # Multi-scale temporal differences
    diff1 = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
    diff3 = torch.cat([torch.zeros_like(x[:, :3]), x[:, 3:] - x[:, :-3]], dim=1)
    diff6 = torch.cat([torch.zeros_like(x[:, :6]), x[:, 6:] - x[:, :-6]], dim=1)
    diff12 = torch.cat([torch.zeros_like(x[:, :12]), x[:, 12:] - x[:, :-12]], dim=1)
    diff24 = torch.cat([torch.zeros_like(x[:, :24]), x[:, 24:] - x[:, :-24]], dim=1)

    # Spatial hydraulic slope between consecutive stations along the Rhine
    spatial_slope = x[:, :, :-1] - x[:, :, 1:]  # (B, T, 6)
    # Non-linear rating-curve proxy (signed power law)
    quad_signed = x_rel * torch.abs(x_rel)

    features = torch.cat(
        [x, x_rel, diff1, diff3, diff6, diff12, diff24, spatial_slope, quad_signed],
        dim=-1,
    )

    out, h_n = self.gru(features[:, -self.window:, :])
    state_summary = torch.cat([h_n[0], h_n[1]], dim=-1)  # (B, 2*hidden)

    # Route upstream waves at continuous flow-dependent fractional lags
    wave_signals = torch.cat(
        [x_rel[:, -self.window:, :], diff3[:, -self.window:, :], diff12[:, -self.window:, :]],
        dim=-1,
    )
    routed_waves = self.wave_router(wave_signals, state_summary)  # (B, H, 21)

    lag_states = [out[:, -6, :], out[:, -12, :], out[:, -24, :], out[:, -48, :]]
    recent_flat = torch.cat([x_rel[:, -24:, :], diff1[:, -24:, :]], dim=-1).reshape(B, -1)
    combined = torch.cat([state_summary, *lag_states, recent_flat], dim=-1)

    global_out = self.global_head(combined).view(B, self.horizon, 2)
    direct_delta = global_out[:, :, 0]  # (B, H)
    inc_velocity = torch.cumsum(global_out[:, :, 1], dim=1)  # Kinematic integration (B, H)

    # Fuse global trajectories with continuous-time routed upstream wave arrivals at each lead h
    step_features = torch.cat([routed_waves, direct_delta.unsqueeze(-1), inc_velocity.unsqueeze(-1)], dim=-1)
    wave_correction = self.horizon_mixer(step_features).squeeze(-1)  # (B, H)

    return last_q + 0.5 * (direct_delta + inc_velocity) + wave_correction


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
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  # Directly optimize MAE (L1 loss) + a small bias penalty to align with the evaluation metric
  mae = torch.mean(torch.abs(pred - target))
  bias_penalty = torch.mean(torch.abs(torch.mean(pred - target, dim=0)))
  return mae + 0.1 * bias_penalty


# EVOLVE-BLOCK-END
