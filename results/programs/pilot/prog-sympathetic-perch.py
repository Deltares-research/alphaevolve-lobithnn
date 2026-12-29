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


class LobithNet(nn.Module):
  """Residual GRU + direct linear path with temporal derivative features."""

  def __init__(self, lookback: int, n_features: int, horizon: int, hidden: int = 192, dropout: float = 0.15):
    super().__init__()
    self.lookback = lookback
    # Features: raw (7) + 1h diff (7) + 6h diff (7) = 21
    in_dim = n_features * 3
    self.gru = nn.GRU(
        in_dim,
        hidden,
        num_layers=2,
        batch_first=True,
        dropout=dropout,
    )
    self.head = nn.Sequential(
        nn.Linear(hidden * 2, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon),
    )
    # Direct linear autoregressive path on recent 48 hours of all features
    self.recent_len = min(48, lookback)
    self.ar_linear = nn.Linear(self.recent_len * n_features, horizon)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Last observed target value (lobith_q is index 6) as persistence baseline
    last_q = x[:, -1:, 6]

    # Compute 1-hour and 6-hour first differences
    diff1 = torch.cat([torch.zeros_like(x[:, :1, :]), x[:, 1:, :] - x[:, :-1, :]], dim=1)
    diff6 = torch.cat([torch.zeros_like(x[:, :6, :]), x[:, 6:, :] - x[:, :-6, :]], dim=1)
    feat = torch.cat([x, diff1, diff6], dim=-1)

    out, h_n = self.gru(feat)
    # Combine last layer final hidden state and mean over recent 24 hours
    h_last = h_n[-1]
    h_recent = out[:, -24:, :].mean(dim=1)
    delta_rnn = self.head(torch.cat([h_last, h_recent], dim=-1))

    recent_flat = x[:, -self.recent_len:, :].reshape(x.size(0), -1)
    delta_ar = self.ar_linear(recent_flat)

    return last_q + delta_rnn + delta_ar


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return LobithNet(lookback, n_features, horizon)


def get_training_config() -> dict:
  return {
      "batch_size": 256,
      "max_epochs": 100,
      "patience": 15,
      "grad_clip": 1.0,  # Keras Adam(clipnorm=1.0) in the tryout seed
      "scheduler_step": "epoch",
  }


def configure_optimizer(model: nn.Module, cfg: dict):
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  mae_loss = nn.functional.smooth_l1_loss(pred, target, beta=0.05)
  bias_loss = torch.mean(torch.abs(torch.mean(pred - target, dim=0)))
  return mae_loss + 0.1 * bias_loss


# EVOLVE-BLOCK-END
