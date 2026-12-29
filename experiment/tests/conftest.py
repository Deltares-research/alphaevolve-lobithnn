import os
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))

TINY_PROGRAM = '''
import torch
from torch import nn

# EVOLVE-BLOCK-START
class Tiny(nn.Module):
  def __init__(self, lookback, horizon, n_features):
    super().__init__()
    self.lin = nn.Linear(24 * n_features, horizon)
  def forward(self, x):
    return self.lin(x[:, -24:, :].reshape(x.shape[0], -1))

def build_model(lookback, horizon, n_features):
  return Tiny(lookback, horizon, n_features)

def get_training_config():
  return {"batch_size": 64, "max_epochs": 3, "patience": 5}

def configure_optimizer(model, cfg):
  return torch.optim.Adam(model.parameters(), lr=3e-3), None

def loss_fn(pred, target):
  return torch.mean((pred - target) ** 2)
# EVOLVE-BLOCK-END
'''


@pytest.fixture(autouse=True)
def fast_env(monkeypatch):
  monkeypatch.setenv("LOBITHNN_SYNTHETIC", "1")
  monkeypatch.setenv("LOBITHNN_DEVICE", "cpu")
  monkeypatch.setenv("LOBITHNN_MLFLOW", "0")
  monkeypatch.setenv("LOBITHNN_TRAIN_STRIDE", "10")
  monkeypatch.setenv("LOBITHNN_BIAS_TAU", "none")
  monkeypatch.delenv("LOBITHNN_TIME_BUDGET_S", raising=False)
  monkeypatch.delenv("LOBITHNN_MAX_EPOCHS", raising=False)
  monkeypatch.setenv("LOBITHNN_REPO", str(EXP.parent))
  os.environ.pop("VIRTUAL_ENV", None)


@pytest.fixture
def tiny_program(tmp_path):
  p = tmp_path / "initial_program.py"
  p.write_text(TINY_PROGRAM, encoding="utf-8")
  return p
