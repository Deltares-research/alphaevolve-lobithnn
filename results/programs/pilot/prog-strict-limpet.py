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


class HydroKinematicNet(nn.Module):
  """Hybrid Kinematic-Residual network predicting discharge deltas from multi-scale derivatives."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 192, dropout: float = 0.15):
    super().__init__()
    self.lags = [1, 3, 6, 12, 24]
    in_channels = n_features * (1 + len(self.lags))

    # 1D Conv stem to extract local flood-wave propagation patterns
    self.conv_stem = nn.Sequential(
        nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Conv1d(hidden, hidden, kernel_size=5, dilation=2, padding=4),
        nn.GELU(),
    )

    # Recurrent tracker for full 240h basin memory
    self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=dropout)

    # Direct lag-projection over the most relevant 72h travel-time window
    self.recent_steps = min(72, lookback)
    self.direct_linear = nn.Linear(in_channels * self.recent_steps, hidden)

    # Prediction head outputting delta relative to last observed lobith_q
    self.head = nn.Sequential(
        nn.Linear(hidden * 3, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon),
    )

    # Linear persistence/autoregressive skip from the last 48 hours of lobith_q deltas
    self.ar_steps = min(48, lookback - 1)
    self.ar_skip = nn.Linear(self.ar_steps, horizon)

  def _compute_kinematics(self, x: torch.Tensor) -> torch.Tensor:
    features = [x]
    for lag in self.lags:
      diff = torch.zeros_like(x)
      diff[:, lag:, :] = x[:, lag:, :] - x[:, :-lag, :]
      features.append(diff)
    return torch.cat(features, dim=-1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    last_q = x[:, -1:, 6]  # (B, 1) - last observed Lobith discharge

    # Compute multi-scale temporal derivatives: (B, T, F * 6)
    kin = self._compute_kinematics(x)

    # Conv + GRU pathway
    c_out = self.conv_stem(kin.transpose(1, 2)).transpose(1, 2)
    gru_out, _ = self.gru(c_out)
    h_last = gru_out[:, -1, :]
    h_mean = torch.mean(gru_out[:, -48:, :], dim=1)

    # Direct recent window pathway (captures exact upstream lag times)
    recent_flat = kin[:, -self.recent_steps :, :].reshape(x.size(0), -1)
    h_direct = torch.nn.functional.gelu(self.direct_linear(recent_flat))

    combined = torch.cat([h_last, h_mean, h_direct], dim=-1)
    delta_pred = self.head(combined)

    # Autoregressive recent lobith_q differences relative to last_q
    recent_q_diffs = x[:, -self.ar_steps - 1 : -1, 6] - last_q
    ar_delta = self.ar_skip(recent_q_diffs)

    return last_q + delta_pred + ar_delta


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return HydroKinematicNet(lookback, horizon, n_features)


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
      optimizer, mode="min", factor=0.5, patience=4, min_lr=5e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  err = pred - target
  # Smooth L1 with small beta approximates MAE closely while staying smooth at 0
  mae_loss = torch.nn.functional.smooth_l1_loss(pred, target, beta=0.02)
  # Penalize systematic bias per lead time across the batch
  bias_penalty = torch.mean(torch.abs(torch.mean(err, dim=0)))
  return mae_loss + 0.15 * bias_penalty


# EVOLVE-BLOCK-END
