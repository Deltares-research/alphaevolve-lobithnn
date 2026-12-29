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


class LobithForecaster(nn.Module):
  """Residual GRU + direct recent-window skip connection anchored on persistence."""

  def __init__(
      self,
      lookback: int,
      horizon: int,
      n_features: int,
      hidden: int = 256,
      dropout: float = 0.15,
  ):
    super().__init__()
    self.lookback = lookback
    self.horizon = horizon
    self.n_features = n_features

    # Raw features + 1h, 6h, and 24h finite differences
    in_channels = n_features * 4
    self.gru = nn.GRU(
        input_size=in_channels,
        hidden_size=hidden,
        num_layers=2,
        batch_first=True,
        dropout=dropout,
    )
    self.norm = nn.LayerNorm(hidden * 2)
    self.dropout = nn.Dropout(dropout)
    self.rnn_head = nn.Sequential(
        nn.Linear(hidden * 2, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon),
    )

    # Direct linear/MLP pathway on recent 72 hours of levels & discharge
    self.recent_steps = min(72, lookback)
    self.ar_head = nn.Sequential(
        nn.Linear(self.recent_steps * n_features, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon),
    )

  def _diff_pad(self, x: torch.Tensor, lag: int) -> torch.Tensor:
    diff = x[:, lag:, :] - x[:, :-lag, :]
    pad = torch.zeros(
        x.size(0), lag, x.size(2), dtype=x.dtype, device=x.device
    )
    return torch.cat([pad, diff], dim=1)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Last observed lobith_q (index 6) as persistence baseline
    last_q = x[:, -1:, 6]

    d1 = self._diff_pad(x, 1)
    d6 = self._diff_pad(x, 6)
    d24 = self._diff_pad(x, 24)
    feats = torch.cat([x, d1, d6, d24], dim=-1)

    out, h_n = self.gru(feats)
    # Combine last hidden state and mean of recent 24h hidden states
    h_last = h_n[-1]
    h_recent_mean = out[:, -24:, :].mean(dim=1)
    h_comb = self.norm(torch.cat([h_last, h_recent_mean], dim=-1))
    delta_rnn = self.rnn_head(self.dropout(h_comb))

    recent_flat = x[:, -self.recent_steps :, :].reshape(x.size(0), -1)
    delta_ar = self.ar_head(recent_flat)

    return last_q + delta_rnn + delta_ar


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return LobithForecaster(lookback, horizon, n_features)


def get_training_config() -> dict:
  return {
      "batch_size": 256,
      "max_epochs": 100,
      "patience": 15,
      "grad_clip": 1.0,  # Keras Adam(clipnorm=1.0) in the tryout seed
      "scheduler_step": "epoch",
  }


def configure_optimizer(model: nn.Module, cfg: dict):
  del cfg
  optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  err = pred - target
  smooth_l1 = nn.functional.smooth_l1_loss(pred, target, beta=0.02)
  mse = torch.mean(err ** 2)
  # Penalize systematic bias per lead time across the batch
  bias_penalty = torch.mean(torch.abs(torch.mean(err, dim=0)))
  return smooth_l1 + 0.05 * mse + 0.15 * bias_penalty


# EVOLVE-BLOCK-END
