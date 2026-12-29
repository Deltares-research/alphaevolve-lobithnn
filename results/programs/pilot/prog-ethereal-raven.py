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


class DifferentiableAdvectionRouter(nn.Module):
  """Routes upstream signals to each future horizon via regime-dependent continuous Gaussian time-delay kernels."""

  def __init__(self, lookback: int, horizon: int, n_features: int, context_dim: int):
    super().__init__()
    self.lookback = lookback
    self.horizon = horizon
    self.n_features = n_features

    # Register lookback time-lag coordinate grid: 0 (most recent) to lookback-1 (oldest)
    lags = torch.arange(lookback - 1, -1, -1, dtype=torch.float32)  # (L,) where index -1 is lag 0
    self.register_buffer("lags", lags.view(1, 1, 1, lookback))

    # Predicts dynamic travel time (mu_lag) and dispersion width (sigma_lag) per (station, horizon)
    # conditioned on the current hydrological regime context.
    self.lag_predictor = nn.Sequential(
        nn.Linear(context_dim, 128),
        nn.GELU(),
        nn.Linear(128, n_features * horizon * 2),
    )

    # Initialize prior physical travel times along the Rhine (in hours of lookback)
    # Stations 0..5 (Wesel -> Kaub) have increasing travel times to Lobith (station 6)
    with torch.no_grad():
      init_bias = torch.zeros(n_features, horizon, 2)
      station_base_lags = torch.tensor([6.0, 14.0, 22.0, 30.0, 36.0, 44.0, 2.0])[:n_features]
      lead_hours = torch.arange(1, horizon + 1, dtype=torch.float32)
      for s in range(n_features):
        # The further into the future h we predict, the more recent the upstream wave was at station s,
        # or if h < travel_time, the wave already passed station s at lag = (travel_time - h)
        prior_lag = torch.clamp(station_base_lags[s] - 0.6 * lead_hours, min=0.5, max=lookback - 1.0)
        init_bias[s, :, 0] = torch.logit(prior_lag / float(lookback))
        init_bias[s, :, 1] = 0.5  # initial log-width (~3-6 hours dispersion)
      self.lag_predictor[-1].weight.mul_(0.1)
      self.lag_predictor[-1].bias.copy_(init_bias.reshape(-1))

  def forward(self, x_aug: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    # x_aug: (B, L, C_aug), we route the primary 7 stations + their 6h derivatives (first 14 channels)
    B, L, _ = x_aug.shape
    routed_channels = min(x_aug.shape[-1], self.n_features * 2)
    x_route = x_aug[:, :, :routed_channels]  # (B, L, 2*F)

    params = self.lag_predictor(context).view(B, self.n_features, self.horizon, 2)
    # Mean lag in [0, lookback - 1]
    mu = torch.sigmoid(params[..., 0:1]) * (self.lookback - 1.0)  # (B, F, H, 1)
    # Dispersion sigma in [1.0, 24.0] hours
    sigma = 1.0 + 23.0 * torch.sigmoid(params[..., 1:2])  # (B, F, H, 1)

    # Compute continuous Gaussian advection kernels over the lookback window
    dist_sq = -0.5 * ((self.lags - mu) / sigma) ** 2  # (B, F, H, L)
    weights = torch.softmax(dist_sq, dim=-1)  # (B, F, H, L)

    # Apply station-specific lag weights to both raw station levels and their velocities
    x_levels = x_route[:, :, :self.n_features].permute(0, 2, 1).unsqueeze(2)  # (B, F, 1, L)
    routed_levels = torch.sum(weights * x_levels, dim=-1)  # (B, F, H)

    x_vel = x_route[:, :, self.n_features:routed_channels].permute(0, 2, 1).unsqueeze(2)  # (B, F, 1, L)
    routed_vel = torch.sum(weights * x_vel, dim=-1)  # (B, F, H)

    return torch.cat([routed_levels, routed_vel], dim=1).permute(0, 2, 1)  # (B, H, 2*F)


class HydroLagRouterNet(nn.Module):
  """Physics-informed Hydrological Routing + Multi-Scale Temporal & Kinematic Taylor Network."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 192, dropout: float = 0.15):
    super().__init__()
    self.lookback = lookback
    self.horizon = horizon
    self.n_features = n_features

    # Augmented feature count:
    # 7 raw + 7 diff_1h + 7 diff_6h + 7 diff_24h + 6 spatial_slopes + 1 lobith_accel = 35 features
    aug_features = n_features * 4 + (n_features - 1) + 1

    # Multi-scale dilated temporal convolutions for local & flood-wave context
    self.conv_in = nn.Sequential(
        nn.Conv1d(aug_features, hidden, kernel_size=3, padding=1),
        nn.GELU(),
        nn.Dropout(dropout),
    )
    self.tcn1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2)
    self.tcn2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=6, dilation=6)
    self.tcn_norm = nn.LayerNorm(hidden)

    # Recurrent state encoder over full sequence
    self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout)

    # Differentiable Advection-Dispersion Router
    context_dim = hidden * 2 + aug_features
    self.advection_router = DifferentiableAdvectionRouter(lookback, horizon, n_features, context_dim)

    # Horizon-specific decoder combining global state + routed upstream wave at each lead time h
    self.horizon_embed = nn.Parameter(torch.randn(1, horizon, 32) * 0.02)
    decoder_in_dim = context_dim + (2 * n_features) + 32
    self.horizon_decoder = nn.Sequential(
        nn.Linear(decoder_in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2),
        nn.GELU(),
        nn.Linear(hidden // 2, 1),
    )

    # Direct linear skip from recent Lobith trajectory & upstream diffs to horizon
    recent_window = 24
    self.direct_linear = nn.Linear(recent_window * n_features, horizon)
    nn.init.zeros_(self.direct_linear.weight)
    nn.init.zeros_(self.direct_linear.bias)

    # Learnable damping for kinematic Taylor velocity projection
    self.kinematic_decay = nn.Parameter(torch.linspace(0.8, 0.05, horizon).view(1, horizon))
    self.direct_gate = nn.Parameter(torch.tensor(0.2))

  def _engineer_hydro_features(self, x: torch.Tensor) -> torch.Tensor:
    # 1. Multi-scale temporal derivatives (velocity of water rise/fall)
    d1 = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
    d6 = torch.cat([torch.zeros_like(x[:, :6]), x[:, 6:] - x[:, :-6]], dim=1) / 6.0
    d24 = torch.cat([torch.zeros_like(x[:, :24]), x[:, 24:] - x[:, :-24]], dim=1) / 24.0

    # 2. Spatial hydraulic gradients between consecutive stations along the Rhine
    spatial_grads = x[:, :, :-1] - x[:, :, 1:]

    # 3. Second-order acceleration at Lobith (index -1)
    lobith_d1 = d1[:, :, -1:]
    lobith_accel = torch.cat([torch.zeros_like(lobith_d1[:, :3]), lobith_d1[:, 3:] - lobith_d1[:, :-3]], dim=1) / 3.0

    return torch.cat([x, d1, d6, d24, spatial_grads, lobith_accel], dim=-1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    # Anchor 1: Persistence (last observed standardised discharge at Lobith)
    q_last = x[:, -1:, -1]  # (B, 1)

    # Anchor 2: Kinematic recent velocity at Lobith (smoothed 3-hour rate of change)
    q_vel = (x[:, -1:, -1] - x[:, -4:-3, -1]) / 3.0  # (B, 1)
    kinematic_anchor = q_last + q_vel * torch.relu(self.kinematic_decay)

    # Physics feature augmentation
    x_aug = self._engineer_hydro_features(x)  # (B, L, C_aug)

    # Multi-scale TCN + residual
    h_conv = self.conv_in(x_aug.permute(0, 2, 1))
    h_tcn = h_conv + torch.nn.functional.gelu(self.tcn1(h_conv)) + torch.nn.functional.gelu(self.tcn2(h_conv))
    h_seq = self.tcn_norm(h_tcn.permute(0, 2, 1))

    # GRU sequence encoding
    gru_out, h_n = self.gru(h_seq)
    # Combine last hidden state, recent 12h mean state, and instant augmented features
    context = torch.cat([h_n[-1], gru_out[:, -12:, :].mean(dim=1), x_aug[:, -1, :]], dim=-1)  # (B, context_dim)

    # Route upstream flood waves specifically for each forecast horizon step h=1..48
    routed_waves = self.advection_router(x_aug, context)  # (B, H, 2*F)

    # Decode horizon-specific residual delta_Q
    context_expanded = context.unsqueeze(1).expand(B, self.horizon, -1)
    h_emb = self.horizon_embed.expand(B, self.horizon, -1)
    dec_in = torch.cat([context_expanded, routed_waves, h_emb], dim=-1)
    delta_q = self.horizon_decoder(dec_in).squeeze(-1)  # (B, H)

    # Direct linear autoregressive correction on the last 24 hours
    recent_flat = (x[:, -24:, :] - x[:, -1:, :]).reshape(B, -1)
    linear_corr = self.direct_linear(recent_flat)

    return kinematic_anchor + delta_q + self.direct_gate * linear_corr


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return HydroLagRouterNet(lookback, horizon, n_features, hidden=192, dropout=0.15)


def get_training_config() -> dict:
  return {
      "batch_size": 256,
      "max_epochs": 85,
      "patience": 15,
      "grad_clip": 1.0,
      "scheduler_step": "epoch",
  }


def configure_optimizer(model: nn.Module, cfg: dict):
  optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer, T_max=cfg["max_epochs"], eta_min=2e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  # 1. Sharp Smooth-L1 loss (approximates MAE while remaining C1-differentiable near 0)
  mae_surrogate = torch.nn.functional.smooth_l1_loss(pred, target, beta=0.02)

  # 2. Explicit batch-level horizon bias penalty (aligns directly with mean_abs_bias guardrail)
  horizon_bias = torch.mean(torch.abs(torch.mean(pred - target, dim=0)))

  # 3. Hydrograph slope consistency loss (first-order temporal derivative matching)
  pred_diff = pred[:, 1:] - pred[:, :-1]
  target_diff = target[:, 1:] - target[:, :-1]
  slope_loss = torch.nn.functional.smooth_l1_loss(pred_diff, target_diff, beta=0.01)

  return mae_surrogate + 0.15 * horizon_bias + 0.25 * slope_loss


# EVOLVE-BLOCK-END
