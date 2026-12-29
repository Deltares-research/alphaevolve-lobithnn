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


class DirectHydroRouter(nn.Module):
  """RNN-free multi-scale lag-difference router anchored on Lobith persistence."""

  def __init__(self, lookback: int, horizon: int, n_features: int, hidden: int = 256):
    super().__init__()
    # Recent 48h at full 1h resolution (centered) + 240h at 6h average resolution (centered) + last value
    in_dim = (48 + lookback // 6 + 1) * n_features
    self.net = nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, horizon),
    )
    # Initialize final layer near zero so model starts as pure persistence
    nn.init.zeros_(self.net[-1].weight)
    nn.init.zeros_(self.net[-1].bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    last = x[:, -1:, :]  # (B, 1, F)
    diff = x - last  # Hydrograph changes relative to t=0
    recent = diff[:, -48:, :].reshape(x.size(0), -1)
    coarse = diff.view(x.size(0), -1, 6, x.size(2)).mean(dim=2).reshape(x.size(0), -1)
    feats = torch.cat([last.squeeze(1), recent, coarse], dim=-1)
    return last[:, 0, 6:7] + self.net(feats)


def build_model(lookback: int, horizon: int, n_features: int) -> nn.Module:
  return DirectHydroRouter(lookback, horizon, n_features)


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
      optimizer, mode="min", factor=0.5, patience=4
  )
  return optimizer, scheduler


def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  # Manual variant (not produced by AlphaEvolve): prog-porcelain-bonobo + the batch-level
  # per-lead bias penalty used by prog-nano-panther.
  mae = torch.mean(torch.abs(pred - target))
  bias_penalty = torch.mean(torch.abs(torch.mean(pred - target, dim=0)))
  return mae + 0.1 * bias_penalty


# EVOLVE-BLOCK-END
