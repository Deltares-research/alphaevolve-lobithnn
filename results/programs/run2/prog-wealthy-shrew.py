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
  """Residual forecasting model predicting changes relative to the last observed discharge."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 192, dropout: float = 0.25):
    super().__init__()
    # Input features: raw (7) + rel_to_last (7) + spatial_grad (6) + diff1, diff3, diff6, diff12, diff24 (35) = 55
    in_dim = n_features * 7 + (n_features - 1)
    self.gru = nn.GRU(
        in_dim, hidden, num_layers=2, batch_first=True, dropout=dropout
    )

    # Combine GRU final states, multi-lag GRU outputs, and recent relative features
    recent_steps = 24
    n_lags = 4  # -6, -12, -24, -48
    combined_dim = hidden * (2 + n_lags) + recent_steps * n_features * 2

    self.head = nn.Sequential(
        nn.LayerNorm(combined_dim),
        nn.Dropout(dropout),
        nn.Linear(combined_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon * 2),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (B, T, F) where F=7 and x[:, -1, 6] is the most recent lobith_q
    last_q = x[:, -1:, 6]  # (B, 1)
    x_rel = x - x[:, -1:, :]  # trajectory relative to current level

    # Compute multi-scale temporal differences (padded at the start)
    diff1 = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
    diff3 = torch.cat([torch.zeros_like(x[:, :3]), x[:, 3:] - x[:, :-3]], dim=1)
    diff6 = torch.cat([torch.zeros_like(x[:, :6]), x[:, 6:] - x[:, :-6]], dim=1)
    diff12 = torch.cat([torch.zeros_like(x[:, :12]), x[:, 12:] - x[:, :-12]], dim=1)
    diff24 = torch.cat([torch.zeros_like(x[:, :24]), x[:, 24:] - x[:, :-24]], dim=1)

    spatial_grad = x_rel[:, :, :-1] - x_rel[:, :, 1:]
    features = torch.cat([x, x_rel, spatial_grad, diff1, diff3, diff6, diff12, diff24], dim=-1)

    # Process the last 96 hours (4 days is plenty given 1-2 day travel time)
    out, h_n = self.gru(features[:, -96:, :])  # out: (B, 96, hidden), h_n: (2, B, hidden)

    lag_states = [out[:, -6, :], out[:, -12, :], out[:, -24, :], out[:, -48, :]]
    recent_flat = torch.cat([x_rel[:, -24:, :], diff1[:, -24:, :]], dim=-1).reshape(x.size(0), -1)
    combined = torch.cat([h_n[0], h_n[1], *lag_states, recent_flat], dim=-1)

    raw_out = self.head(combined)
    delta_direct, delta_step = torch.chunk(raw_out, 2, dim=-1)
    delta = delta_direct + torch.cumsum(delta_step * 0.1, dim=-1)
    return last_q + delta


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
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)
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
