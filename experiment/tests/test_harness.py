import ast
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import harness
import utils
from conftest import EXP, TINY_PROGRAM


def test_initial_program_has_evolve_block_and_contract():
  src = (EXP / "initial_program.py").read_text(encoding="utf-8")
  assert src.count("# EVOLVE-BLOCK-START") == 1 and src.count("# EVOLVE-BLOCK-END") == 1
  names = {n.name for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
  assert set(harness.REQUIRED) <= names


def test_seed_model_shape_and_params():
  cand = harness.load_candidate(str(EXP / "initial_program.py"))
  m = cand.build_model(harness.LOOKBACK, harness.HORIZON, harness.N_FEATURES)
  out = m(torch.zeros(2, harness.LOOKBACK, harness.N_FEATURES))
  assert out.shape == (2, harness.HORIZON)
  # Keras LSTM(256) on 7 inputs + Dense(48): 4*256*(7+256+1) + 257*48 = 282,672
  # PyTorch LSTM has two bias vectors: +4*256
  assert sum(p.numel() for p in m.parameters()) == 282_672 + 1024


def test_windows_match_utils_create_sequence():
  rng = np.random.default_rng(1)
  arr = rng.normal(size=(400, 8))
  arr[150, 2] = np.nan  # input NaN
  arr[300, -1] = np.nan  # target NaN
  ws = harness.WindowSet(arr, torch.device("cpu"), torch)
  X_all, Y_all = utils._create_sequence(np.nan_to_num(arr), harness.LOOKBACK, harness.HORIZON)
  assert len(ws.all_t) == len(X_all)
  xb, yb = ws.batch(ws.all_t)
  np.testing.assert_allclose(xb.numpy(), X_all, rtol=1e-6)
  np.testing.assert_allclose(yb.numpy(), Y_all, rtol=1e-6)
  X_ok, _ = utils._create_sequence_handle_nan(arr, harness.LOOKBACK, harness.HORIZON)
  assert len(ws.valid_t) == len(X_ok)


def test_evolution_split_never_contains_test_period():
  df = harness.synthetic_frame()
  df = utils._prepare_dataset(df, harness.PARAM, harness.TARGET)
  fr = harness.split_frames(df, "evolution")
  assert fr["train"].index.max() < fr["val"].index.min()
  assert fr["val"].index.max() < fr["eval"].index.min()
  assert fr["eval"].index.min() >= pd.Timestamp("2016-01-01")
  assert fr["eval"].index.max() < pd.Timestamp("2019-01-01")
  fin = harness.split_frames(df, "final")
  assert fin["eval"].index.min() >= pd.Timestamp("2019-01-01")


def test_bias_penalty_only_above_tau():
  assert harness.compute_score(50.0, 10.0, 20.0, 1.0) == (-50.0, 0.0)
  assert harness.compute_score(50.0, 30.0, 20.0, 1.0) == (-60.0, 10.0)
  assert harness.compute_score(50.0, 30.0, None, 1.0) == (-50.0, 0.0)


def test_diagnose_flags():
  info = {"stop_reason": "early_stopping", "best_epoch": 3, "epochs_run": 10}
  rising = {"train_loss": list(np.linspace(1, 0.1, 10)), "val_loss": [1, .8, .7] + [.72 + .02 * i for i in range(7)],
            "train_mae": list(np.linspace(100, 10, 10)), "val_mae": [100, 80, 70] + [72 + 2 * i for i in range(7)]}
  d = harness.diagnose(rising, info)
  assert d["overfit_flag"] and not d["undertrained_flag"]
  info2 = {"stop_reason": "max_epochs", "best_epoch": 10, "epochs_run": 10}
  falling = {k: list(np.linspace(1, 0.1, 10)) for k in ("train_loss", "val_loss", "train_mae", "val_mae")}
  d2 = harness.diagnose(falling | {"lr": [1e-3] * 10}, info2)
  assert d2["undertrained_flag"] and not d2["overfit_flag"]
  # cosine-annealed to the epoch cap: ending at the cap is by design, not undertrained
  d3 = harness.diagnose(falling | {"lr": list(np.linspace(1e-3, 1e-5, 10))}, info2)
  assert not d3["undertrained_flag"]
  # but stopping on the time budget while improving is always undertrained
  d4 = harness.diagnose(falling | {"lr": list(np.linspace(1e-3, 1e-5, 10))},
                        {"stop_reason": "time_budget", "best_epoch": 10, "epochs_run": 10})
  assert d4["undertrained_flag"]


def _settings(**kw):
  s = harness.settings_from_env("evolution")
  for k, v in kw.items():
    setattr(s, k, v)
  return s


def test_full_run_synthetic(tiny_program):
  res = harness.run(str(tiny_program), _settings())
  assert res["ok"], res.get("error")
  assert math.isfinite(res["metrics"]["score"])
  assert len(res["per_lead"]["mae"]) == harness.HORIZON
  assert res["eval_period"] == "selection"
  assert res["training"]["epochs_run"] == 3


def test_early_stopping_restores_best_weights(tmp_path):
  # Gradient ascent after epoch 1 makes validation worse: best epoch must be 1
  # and the returned model must reproduce the epoch-1 validation MAE.
  prog = TINY_PROGRAM.replace(
      "return torch.mean((pred - target) ** 2)",
      "return -torch.mean((pred - target) ** 2)").replace('"patience": 5', '"patience": 2').replace(
      '"max_epochs": 3', '"max_epochs": 10')
  p = tmp_path / "initial_program.py"
  p.write_text(prog, encoding="utf-8")
  s = _settings()
  cand = harness.load_candidate(str(p))
  df = harness.load_frame(s)
  fr = harness.split_frames(df, "evolution")
  tr, va, _, scaler = utils._data_scaling(fr["train"], fr["val"], fr["eval"])
  dev = torch.device("cpu")
  ws_tr, ws_va = harness.WindowSet(tr, dev, torch), harness.WindowSet(va, dev, torch)
  q_std = float(scaler.scale_[-1])
  model, hist, info = harness.train_candidate(cand, ws_tr, ws_va, s, q_std, torch)
  assert info["stop_reason"] == "early_stopping"
  assert info["best_epoch"] == 1 + int(np.argmin(hist["val_mae"]))
  _, mae = harness._curve_point(model, ws_va, ws_va.valid_t, cand.loss_fn, q_std, 1024, torch)
  assert mae == pytest.approx(min(hist["val_mae"]), rel=1e-4)


def test_evaluation_period_built_only_after_training(tiny_program, monkeypatch):
  events = []
  orig_ws = harness.WindowSet

  class SpyWS(orig_ws):
    def __init__(self, *a, **k):
      events.append("windows")
      super().__init__(*a, **k)

  orig_train = harness.train_candidate

  def spy_train(*a, **k):
    events.append("train_start")
    out = orig_train(*a, **k)
    events.append("train_end")
    return out

  monkeypatch.setattr(harness, "WindowSet", SpyWS)
  monkeypatch.setattr(harness, "train_candidate", spy_train)
  res = harness.run(str(tiny_program), _settings())
  assert res["ok"]
  assert events == ["windows", "windows", "train_start", "train_end", "windows"]
  # The harness source passes only train/val window sets to the candidate.
  src = Path(harness.__file__).read_text(encoding="utf-8")
  assert re.search(r"train_candidate\(cand, ws_train, ws_val,", src)


def test_nan_candidate_fails(tmp_path):
  prog = TINY_PROGRAM.replace("return self.lin(", "return float('nan') * self.lin(")
  p = tmp_path / "initial_program.py"
  p.write_text(prog, encoding="utf-8")
  res = harness.run(str(p), _settings())
  assert not res["ok"]
  assert "Non-finite" in res["error"]


def test_wrong_output_shape_fails(tmp_path):
  prog = TINY_PROGRAM.replace("nn.Linear(24 * n_features, horizon)", "nn.Linear(24 * n_features, 7)")
  p = tmp_path / "initial_program.py"
  p.write_text(prog, encoding="utf-8")
  res = harness.run(str(p), _settings())
  assert not res["ok"] and "shape" in res["error"]
