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
  """Hybrid residual forecaster combining multi-scale hydrological differences,
  direct lag-routing linear pathways, and a recurrent encoder."""

  def __init__(
      self,
      lookback: int,
      horizon: int,
      n_features: int,
      hidden: int = 192,
      dropout: float = 0.15,
  ):
    super().__init__()
    self.lookback = lookback
    self.horizon = horizon
    self.n_features = n_features

    # Input channels per time step:
    # raw (7) + diff_1h (7) + diff_3h (7) + diff_6h (7) + diff_12h (7) + rel_to_last (7) = 42
    in_channels = n_features * 6

    self.input_proj = nn.Sequential(
        nn.Linear(in_channels, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Dropout(dropout),
    )

    self.gru = nn.GRU(
        hidden,
        hidden,
        num_layers=2,
        batch_first=True,
        dropout=dropout,
    )

    # Sample key historical lags covering travel times from Wesel (~6h) to Kaub (~48h+)
    self.sample_lags = [
        1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 42, 48, 60, 72, 96, 120
    ]
    direct_dim = len(self.sample_lags) * n_features * 2 + n_features

    self.direct_linear = nn.Linear(direct_dim, horizon)
    self.direct_mlp = nn.Sequential(
        nn.Linear(direct_dim, hidden),
        nn.LayerNorm(hidden),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon),
    )

    # Recurrent head takes final state + recent steps summary
    self.rnn_head = nn.Sequential(
        nn.LayerNorm(hidden * 2),
        nn.Dropout(dropout),
        nn.Linear(hidden * 2, hidden),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, horizon),
    )

  def _compute_diff(self, x: torch.Tensor, lag: int) -> torch.Tensor:
    diff = torch.zeros_like(x)
    diff[:, lag:, :] = x[:, lag:, :] - x[:, :-lag, :]
    diff[:, :lag, :] = diff[:, lag : lag + 1, :]
    return diff

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Last observed Lobith discharge (feature index 6) as persistence anchor
    last_q = x[:, -1:, 6]  # (B, 1)
    last_all = x[:, -1:, :]  # (B, 1, F)

    # Multi-scale temporal differences
    d1 = self._compute_diff(x, 1)
    d3 = self._compute_diff(x, 3)
    d6 = self._compute_diff(x, 6)
    d12 = self._compute_diff(x, 12)
    rel_last = x - last_all

    seq_feats = torch.cat([x, d1, d3, d6, d12, rel_last], dim=-1)

    # Recurrent pathway over the most relevant recent 120 hours (5 days)
    seq_recent = seq_feats[:, -120:, :]
    h_in = self.input_proj(seq_recent)
    gru_out, h_n = self.gru(h_in)
    # Combine final hidden state with mean of last 12 hours
    rnn_summary = torch.cat([h_n[-1], gru_out[:, -12:, :].mean(dim=1)], dim=-1)
    delta_rnn = self.rnn_head(rnn_summary)

    # Direct lag pathway for precise wave celerity & autoregressive extrapolation
    idx = [self.lookback - 1 - lag for lag in self.sample_lags]
    x_lags = x[:, idx, :] - last_all  # (B, n_lags, F)
    d1_lags = d1[:, idx, :]  # (B, n_lags, F)
    direct_feats = torch.cat(
        [
            last_all.squeeze(1),
            x_lags.reshape(x.size(0), -1),
            d1_lags.reshape(x.size(0), -1),
        ],
        dim=-1,
    )
    delta_direct = self.direct_linear(direct_feats) + self.direct_mlp(direct_feats)

    return last_q + delta_rnn + delta_direct


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return LobithForecaster(lookback, horizon, n_features)


def get_training_config() -> dict:
  return {
      "batch_size": 256,
      "max_epochs": 100,
      "patience": 15,
      "grad_clip": 1.0,
      "scheduler_step": "epoch",
  }


def configure_optimizer(model: nn.Module, cfg: dict):
  del cfg
  optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="min", factor=0.5, patience=4, min_lr=5e-5
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  err = pred - target
  mae = torch.mean(torch.abs(err))
  # Penalize systematic batch bias per lead time to stay well within tau
  bias_penalty = torch.mean(torch.abs(torch.mean(err, dim=0)))
  return mae + 0.1 * bias_penalty


# EVOLVE-BLOCK-END
