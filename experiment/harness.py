"""FROZEN training/evaluation harness for the LobithNN AlphaEvolve experiment.

This file is NOT evolved. It is shown to the LLM as context so candidates know
exactly how their model is trained and scored. The evaluator always runs the
repository copy of this file (never a candidate-supplied copy).

Pipeline (all phases):
  1. Load BfG hourly CSV (> 1997-01-01), remove lobith_q spikes (utils._remove_peaks).
  2. Select 7 inputs + target (utils._prepare_dataset); target lobith_q is last col.
  3. Time-based split (see SPLITS); StandardScaler fitted on TRAIN only.
  4. Windows: x = 240 h of 7 inputs before t, y = lobith_q at t..t+47 (scaled),
     built on the fly from a device tensor (same convention as
     utils._create_sequence; windows with NaN are skipped for train/val).
  5. Frozen training loop calling the candidate's build_model /
     get_training_config / configure_optimizer / loss_fn, with mandatory
     early stopping on validation MAE (m3/s) + best-weight restore, a hard
     epoch cap and a wall-clock budget.
  6. Scoring on the evaluation period after inverse scaling with
     utils._back_scale / utils._post_process / utils.verification_metrics.

Phases:
  evolution : train 1997-2012, val 2013-2015, score on SELECTION 2016-2018.
              The candidate never sees selection data. Test data is not loaded.
  final     : train 1997-2015, val 2016-2018, score on TEST 2019-2021.
  parity    : original notebook recipe: pre-2019 data split 70/30 train/val,
              test 2019-2021, early stopping on the candidate's own val loss.

CLI (used by evaluator.py):
  python harness.py --program <initial_program.py> --output <result.json>
                    [--phase evolution|final|parity] [--seed N]
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import utils  # noqa: E402  (frozen copy of the original LobithNN src/utils.py)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*'H' is deprecated.*")
warnings.filterwarnings("ignore", category=RuntimeWarning)  # log10 of <=0 in nse_log10
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# --------------------------------------------------------------------------
# Fixed problem definition
# --------------------------------------------------------------------------
PARAM = ["wesel_h", "dusseldorf_h", "koln_h", "andernach_h", "koblenz_h", "kaub_h", "lobith_q"]
TARGET = ["lobith_q"]
LOOKBACK = 240
HORIZON = 48
N_FEATURES = len(PARAM)
Q_INPUT_COL = PARAM.index("lobith_q")  # last observed discharge in the input window
DATA_START = "1997-01-01"
CSV_NAME = "bfg_allstation_19810101_20220101.csv"

HARD_MAX_EPOCHS = 100
MAX_PATIENCE = 15
TRAIN_EVAL_SUBSET = 5_000  # fixed train windows for the eval-mode train curve
OVERFIT_MIN_EPOCHS_AFTER_BEST = 5
OVERFIT_REL_TOL = 0.02

DEFAULT_TRAINING_CONFIG = {
    "batch_size": 256,
    "max_epochs": 30,
    "patience": 10,
    "grad_clip": 1.0,
    "scheduler_step": "epoch",  # "epoch" or "batch"
}

PERIODS = {
    # name: (start inclusive, end inclusive)
    "evolution": {
        "train": ("1997-01-01", "2012-12-31 23:00"),
        "val": ("2013-01-01", "2015-12-31 23:00"),
        "eval": ("2016-01-01", "2018-12-31 23:00"),
        "eval_name": "selection",
    },
    "final": {
        "train": ("1997-01-01", "2015-12-31 23:00"),
        "val": ("2016-01-01", "2018-12-31 23:00"),
        "eval": ("2019-01-01", "2022-01-01 00:00"),
        "eval_name": "test",
    },
    # parity: handled specially (ratio split of pre-2019 data, as in the notebook)
    "parity": {"eval": ("2019-01-01", "2022-01-01 00:00"), "eval_name": "test"},
}


@dataclass
class RunSettings:
  phase: str = "evolution"
  seed: int = 2255
  train_stride: int = 3
  time_budget_s: float | None = None  # None = unlimited
  max_epochs_override: int | None = None
  monitor: str = "val_mae"  # "val_mae" (m3/s) or "val_loss" (parity only)
  patience_cap: int = MAX_PATIENCE
  hard_max_epochs: int = HARD_MAX_EPOCHS
  bias_tau: float | None = None  # bias guardrail threshold (m3/s); None = off
  bias_lambda: float = 1.0
  data_path: str | None = None
  synthetic: bool = False
  device: str | None = None
  mlflow: bool = True
  mlflow_experiment: str | None = None
  tags: dict[str, str] = field(default_factory=dict)
  save_model: bool = False


class CandidateError(Exception):
  """The candidate program is invalid or training diverged."""


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def find_data_path(explicit: str | None = None) -> str:
  for p in [explicit, os.environ.get("LOBITHNN_DATA_PATH"), REPO / "data" / CSV_NAME]:
    if p and Path(p).is_file():
      return str(p)
  raise FileNotFoundError(
      f"{CSV_NAME} not found. Put it in {REPO / 'data'} or set LOBITHNN_DATA_PATH."
  )


def synthetic_frame(n_years: int = 26, seed: int = 0) -> pd.DataFrame:
  """Small hydrology-like hourly series covering 1997-2022 (tests only)."""
  rng = np.random.default_rng(seed)
  idx = pd.date_range("1997-01-01 01:00", "2022-01-01 00:00", freq="6h")
  n = len(idx)
  t = np.arange(n)
  base = 2200 + 800 * np.sin(2 * np.pi * t / (365.25 * 4)) + np.cumsum(rng.normal(0, 8, n)) * 0.1
  data = {}
  for i, col in enumerate(PARAM):
    lag = (len(PARAM) - i) * 2
    data[col] = np.roll(base, -lag) / (300.0 if col.endswith("_h") else 1.0) + rng.normal(0, 0.5, n)
  df = pd.DataFrame(data, index=idx)
  return df


def load_frame(settings: RunSettings) -> pd.DataFrame:
  if settings.synthetic:
    df = synthetic_frame()
  else:
    df = pd.read_csv(find_data_path(settings.data_path), index_col=0, parse_dates=True)
    df = df[df.index > DATA_START]
  df = df.copy()
  if not settings.synthetic:
    df.loc[:, "lobith_q"] = utils._remove_peaks(df["lobith_q"].copy())
  return utils._prepare_dataset(df, PARAM, TARGET)  # 7 inputs + target (last)


def split_frames(df_sel: pd.DataFrame, phase: str) -> dict[str, pd.DataFrame]:
  """Return train/val/eval frames for the phase. Eval of 'evolution' = selection."""
  if phase == "parity":
    test_period = ["2019-01-01 00:00:00", "2022-01-01 00:00:00"]
    tr, va, te = utils._data_split_fix_test_period(df_sel, 0.7, 0.3, test_period)
    return {"train": tr, "val": va, "eval": te}
  spec = PERIODS[phase]
  out = {}
  for name in ("train", "val", "eval"):
    a, b = spec[name]
    out[name] = df_sel[(df_sel.index >= a) & (df_sel.index <= b)]
  return out


class WindowSet:
  """Windows over one contiguous period, gathered on the fly on `device`.

  Forecast index t (row of the period frame) uses inputs rows t-L..t-1 and
  targets rows t..t+T-1, exactly as utils._create_sequence. `all_t` holds every
  t in [L, n-T] (the rows utils._post_process expects), `valid_t` those
  without NaN in x or y.
  """

  def __init__(self, scaled: np.ndarray, device, torch_mod):
    torch = torch_mod
    self.torch = torch
    n = scaled.shape[0]
    self.n = n
    self.all_t = np.arange(LOOKBACK, n + 1 - HORIZON)
    x = scaled[:, :-1]
    y = scaled[:, -1]
    x_bad = np.isnan(x).any(axis=1).astype(np.int64)
    y_bad = np.isnan(y).astype(np.int64)
    cx = np.concatenate([[0], np.cumsum(x_bad)])
    cy = np.concatenate([[0], np.cumsum(y_bad)])
    t = self.all_t
    ok_x = (cx[t] - cx[t - LOOKBACK]) == 0
    ok_y = (cy[t + HORIZON] - cy[t]) == 0
    self.valid_x_t = t[ok_x]  # can predict (targets may be NaN -> masked in metrics)
    self.valid_t = t[ok_x & ok_y]  # usable for training / loss
    self.x = torch.tensor(np.nan_to_num(x), dtype=torch.float32, device=device)
    self.y = torch.tensor(np.nan_to_num(y), dtype=torch.float32, device=device)
    self._xoff = torch.arange(-LOOKBACK, 0, device=device)
    self._yoff = torch.arange(0, HORIZON, device=device)
    self.device = device

  def batch(self, t_idx: np.ndarray):
    t = self.torch.as_tensor(t_idx, device=self.device)
    xb = self.x[t[:, None] + self._xoff[None, :]]  # (B, L, F)
    yb = self.y[t[:, None] + self._yoff[None, :]]  # (B, T)
    return xb, yb


# --------------------------------------------------------------------------
# Candidate loading
# --------------------------------------------------------------------------
REQUIRED = ("build_model", "get_training_config", "configure_optimizer", "loss_fn")


def load_candidate(program_path: str):
  spec = importlib.util.spec_from_file_location("lobithnn_candidate", program_path)
  if spec is None or spec.loader is None:
    raise CandidateError(f"Cannot import {program_path}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  missing = [name for name in REQUIRED if not callable(getattr(module, name, None))]
  if missing:
    raise CandidateError(f"Candidate is missing required functions: {missing}")
  return module


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def set_seeds(seed: int, torch) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  torch.backends.cudnn.benchmark = False


def _predict(model, ws: WindowSet, t_idx: np.ndarray, batch_size: int, torch) -> np.ndarray:
  out = []
  model.eval()
  with torch.no_grad():
    for i in range(0, len(t_idx), batch_size):
      xb, _ = ws.batch(t_idx[i : i + batch_size])
      out.append(model(xb).float())
  if not out:
    return np.zeros((0, HORIZON), dtype=np.float32)
  return torch.cat(out).cpu().numpy()


def _curve_point(model, ws: WindowSet, t_idx, loss_fn, q_std: float, bs: int, torch):
  """Eval-mode (dropout off) candidate loss and MAE in m3/s on given windows."""
  model.eval()
  tot_loss, tot_abs, n = 0.0, 0.0, 0
  with torch.no_grad():
    for i in range(0, len(t_idx), bs):
      xb, yb = ws.batch(t_idx[i : i + bs])
      pred = model(xb).float()
      tot_loss += float(loss_fn(pred, yb)) * len(xb)
      tot_abs += float((pred - yb).abs().sum())
      n += len(xb)
  return tot_loss / max(n, 1), tot_abs / max(n * HORIZON, 1) * q_std


def train_candidate(cand, ws_train: WindowSet, ws_val: WindowSet, settings: RunSettings,
                    q_std: float, torch, log_epoch=None) -> tuple[Any, dict, dict]:
  device = ws_train.device
  model = cand.build_model(LOOKBACK, HORIZON, N_FEATURES)
  if not isinstance(model, torch.nn.Module):
    raise CandidateError("build_model must return a torch.nn.Module")
  model = model.to(device)
  n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

  user_cfg = cand.get_training_config() or {}
  if not isinstance(user_cfg, dict):
    raise CandidateError("get_training_config must return a dict")
  cfg = {**DEFAULT_TRAINING_CONFIG, **user_cfg}
  batch_size = int(cfg["batch_size"])
  if not 8 <= batch_size <= 4096:
    raise CandidateError(f"batch_size {batch_size} outside [8, 4096]")
  max_epochs = min(int(cfg["max_epochs"]), settings.hard_max_epochs)
  if settings.max_epochs_override:
    max_epochs = min(settings.max_epochs_override, settings.hard_max_epochs)
  patience = max(1, min(int(cfg["patience"]), settings.patience_cap))
  grad_clip = cfg.get("grad_clip")

  optimizer, scheduler = cand.configure_optimizer(model, cfg)
  plateau = scheduler is not None and isinstance(
      scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

  train_t = ws_train.valid_t[:: max(1, settings.train_stride)]
  val_t = ws_val.valid_t
  rng = np.random.default_rng(settings.seed)
  sub = ws_train.valid_t
  if len(sub) > TRAIN_EVAL_SUBSET:
    sub = np.sort(rng.choice(sub, TRAIN_EVAL_SUBSET, replace=False))
  if len(train_t) == 0 or len(val_t) == 0:
    raise CandidateError("Empty train or validation windows")

  # Sanity check output shape before spending time.
  xb, yb = ws_train.batch(train_t[: min(4, len(train_t))])
  model.eval()
  with torch.no_grad():
    out = model(xb)
  if tuple(out.shape) != tuple(yb.shape):
    raise CandidateError(f"Model output shape {tuple(out.shape)} != expected {tuple(yb.shape)}")

  hist = {k: [] for k in ("train_loss_batch", "train_loss", "val_loss", "train_mae", "val_mae", "lr", "epoch_s")}
  best_score, best_epoch, best_state = math.inf, -1, None
  stop_reason = "max_epochs"
  t0 = time.time()
  epochs_run = 0
  for epoch in range(max_epochs):
    te = time.time()
    model.train()
    perm = train_t[rng.permutation(len(train_t))]
    run_loss, nb = 0.0, 0
    for i in range(0, len(perm), batch_size):
      xb, yb = ws_train.batch(perm[i : i + batch_size])
      optimizer.zero_grad(set_to_none=True)
      pred = model(xb)
      loss = cand.loss_fn(pred, yb)
      if not torch.isfinite(loss):
        raise CandidateError(f"Non-finite training loss at epoch {epoch}")
      loss.backward()
      if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
      optimizer.step()
      if scheduler is not None and not plateau and cfg.get("scheduler_step") == "batch":
        scheduler.step()
      run_loss += float(loss.detach())
      nb += 1
    tr_loss, tr_mae = _curve_point(model, ws_train, sub, cand.loss_fn, q_std, 1024, torch)
    va_loss, va_mae = _curve_point(model, ws_val, val_t, cand.loss_fn, q_std, 1024, torch)
    if not (math.isfinite(va_loss) and math.isfinite(va_mae)):
      raise CandidateError(f"Non-finite validation metric at epoch {epoch}")
    lr = float(optimizer.param_groups[0]["lr"])
    if scheduler is not None:
      if plateau:
        scheduler.step(va_mae)
      elif cfg.get("scheduler_step") != "batch":
        scheduler.step()
    epochs_run = epoch + 1
    for k, v in (("train_loss_batch", run_loss / max(nb, 1)), ("train_loss", tr_loss),
                 ("val_loss", va_loss), ("train_mae", tr_mae), ("val_mae", va_mae),
                 ("lr", lr), ("epoch_s", time.time() - te)):
      hist[k].append(float(v))
    monitor_val = va_mae if settings.monitor == "val_mae" else va_loss
    improved = monitor_val < best_score - 1e-9
    if improved:
      best_score, best_epoch = monitor_val, epoch
      best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    print(f"epoch {epoch + 1:3d}/{max_epochs} loss={tr_loss:.5f} val_loss={va_loss:.5f} "
          f"train_mae={tr_mae:.2f} val_mae={va_mae:.2f} m3/s lr={lr:.2e} "
          f"{hist['epoch_s'][-1]:.1f}s{' *' if improved else ''}", flush=True)
    if log_epoch:
      log_epoch(epoch, {k: hist[k][-1] for k in hist})
    if epoch - best_epoch >= patience:
      stop_reason = "early_stopping"
      break
    if settings.time_budget_s and time.time() - t0 > settings.time_budget_s:
      stop_reason = "time_budget"
      break

  if best_state is not None:
    model.load_state_dict(best_state)
  info = {
      "n_params": n_params,
      "batch_size": batch_size,
      "max_epochs": max_epochs,
      "patience": patience,
      "epochs_run": epochs_run,
      "best_epoch": best_epoch + 1,  # 1-based
      "stop_reason": stop_reason,
      "train_time_s": time.time() - t0,
      "n_train_windows": int(len(train_t)),
      "n_val_windows": int(len(val_t)),
      "config": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else repr(v))
                 for k, v in cfg.items()},
  }
  return model, hist, info


def diagnose(hist: dict, info: dict) -> dict:
  """Automatic over/under-fitting flags from the eval-mode curves."""
  def overfit(train, val):
    if len(val) < 2:
      return False
    b = int(np.argmin(val))
    after = len(val) - 1 - b
    return bool(after >= OVERFIT_MIN_EPOCHS_AFTER_BEST
                and val[-1] > val[b] * (1 + OVERFIT_REL_TOL)
                and train[-1] < train[b])

  of_loss = overfit(hist["train_loss"], hist["val_loss"])
  of_mae = overfit(hist["train_mae"], hist["val_mae"])
  # Still improving when stopped by the epoch cap or time budget. Not flagged when the
  # epoch cap was reached with an LR schedule that had already annealed (< 10% of the
  # initial LR): ending at the cap is then by design (e.g. cosine to max_epochs).
  lr = hist.get("lr") or [1.0]
  annealed = lr[-1] <= 0.1 * lr[0]
  undertrained = (info["stop_reason"] != "early_stopping"
                  and info["best_epoch"] >= info["epochs_run"] - 1
                  and not (info["stop_reason"] == "max_epochs" and annealed))
  b = info["best_epoch"] - 1
  tr_mae_best = hist["train_mae"][b] if b >= 0 else float("nan")
  va_mae_best = hist["val_mae"][b] if b >= 0 else float("nan")
  return {
      "overfit_flag": bool(of_loss or of_mae),
      "overfit_loss_curve": of_loss,
      "overfit_mae_curve": of_mae,
      "undertrained_flag": bool(undertrained),
      "train_mae_at_best": float(tr_mae_best),
      "val_mae_at_best": float(va_mae_best),
      "val_over_train_mae": float(va_mae_best / tr_mae_best) if tr_mae_best else float("nan"),
  }


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def score_period(pred_scaled_valid: np.ndarray, ws: WindowSet, frame: pd.DataFrame,
                 scaler, var_tot: int) -> dict:
  """Per-lead metrics in m3/s via the original utils post-processing."""
  n_all = len(ws.all_t)
  pred_full = np.full((n_all, HORIZON), np.nan, dtype=np.float64)
  pos = np.searchsorted(ws.all_t, ws.valid_x_t)
  pred_full[pos] = pred_scaled_valid
  y_full = np.stack([ws.y.cpu().numpy()[t : t + HORIZON] for t in ws.all_t])
  y_nan = np.isnan(frame.values[:, -1])
  y_mask = np.stack([y_nan[t : t + HORIZON] for t in ws.all_t])
  y_full = y_full.astype(np.float64)
  y_full[y_mask] = np.nan
  # persistence: last observed lobith_q (input column), repeated over the horizon
  xq = ws.x.cpu().numpy()[:, Q_INPUT_COL].astype(np.float64)
  xq_nan = np.isnan(frame.values[:, Q_INPUT_COL])
  pers = np.full((n_all, HORIZON), np.nan)
  last = xq[ws.all_t - 1]
  last[xq_nan[ws.all_t - 1]] = np.nan
  pers[:] = last[:, None]

  # inverse scale the target column (persistence uses the same target scaler; the
  # input lobith_q column and the target column hold identical data)
  pred_bs = utils._back_scale(pred_full, HORIZON, var_tot, scaler)
  y_bs = utils._back_scale(y_full, HORIZON, var_tot, scaler)
  pers_bs = utils._back_scale(pers, HORIZON, var_tot, scaler)

  m = utils.verification_metrics(utils._post_process(frame, LOOKBACK, HORIZON, pred_bs, y_bs))
  mp = utils.verification_metrics(utils._post_process(frame, LOOKBACK, HORIZON, pers_bs, y_bs))
  per_lead = {
      "mae": [float(v) for v in m["MAE"]],
      "bias": [float(v) for v in m["BIAS"]],
      "nse": [float(v) for v in m["NSE"]],
      "kge": [float(v) for v in m["KGE"]],
      "persistence_mae": [float(v) for v in mp["MAE"]],
  }
  # bias per flow regime (terciles of observed flow), averaged over leads
  obs = y_bs.ravel()
  err = (pred_bs - y_bs).ravel()
  ok = np.isfinite(obs) & np.isfinite(err)
  q1, q2 = np.nanpercentile(obs[ok], [33.33, 66.67])
  regime = {}
  for name, sel in (("low", obs < q1), ("mid", (obs >= q1) & (obs < q2)), ("high", obs >= q2)):
    s = ok & sel
    regime[f"bias_{name}_flow"] = float(err[s].mean()) if s.any() else float("nan")
    regime[f"mae_{name}_flow"] = float(np.abs(err[s]).mean()) if s.any() else float("nan")
  regime["flow_tercile_bounds"] = [float(q1), float(q2)]
  return {"per_lead": per_lead, "regime": regime, "pred_bs": pred_bs, "y_bs": y_bs}


def mae_bands(v: list[float]) -> dict[str, float]:
  a = np.asarray(v, dtype=float)
  return {"mae_short": float(a[:6].mean()), "mae_mid": float(a[6:24].mean()),
          "mae_long": float(a[24:48].mean())}


def compute_score(mean_mae: float, mean_abs_bias: float, tau: float | None, lam: float) -> tuple[float, float]:
  """score = -(MAE + lambda * max(0, |bias| - tau)). Returns (score, penalty)."""
  penalty = 0.0 if tau is None else lam * max(0.0, mean_abs_bias - tau)
  return -(mean_mae + penalty), penalty


def load_calibration() -> dict:
  p = HERE / "calibration.json"
  if p.is_file():
    return json.loads(p.read_text(encoding="utf-8"))
  return {}


# --------------------------------------------------------------------------
# MLflow (best effort: never fails an evaluation)
# --------------------------------------------------------------------------
class Tracker:
  def __init__(self, settings: RunSettings, program_path: str | None):
    self.run = None
    self.mlflow = None
    if not settings.mlflow:
      return
    try:
      import mlflow
      uri = os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{(REPO / 'mlflow.db').as_posix()}"
      mlflow.set_tracking_uri(uri)
      exp_name = settings.mlflow_experiment or os.environ.get(
          "LOBITHNN_MLFLOW_EXPERIMENT") or f"lobithnn/{settings.phase}"
      if mlflow.get_experiment_by_name(exp_name) is None:
        art = (REPO / "mlartifacts").as_uri()
        mlflow.create_experiment(exp_name, artifact_location=art)
      mlflow.set_experiment(exp_name)
      self.run = mlflow.start_run()
      self.mlflow = mlflow
      tags = {"phase": settings.phase, "seed": str(settings.seed),
              "train_stride": str(settings.train_stride), **settings.tags}
      if program_path:
        code = Path(program_path).read_text(encoding="utf-8")
        tags["code_sha256"] = hashlib.sha256(code.encode()).hexdigest()[:16]
        mlflow.log_text(code, "program/initial_program.py")
      if os.environ.get("LOBITHNN_AE_EXPERIMENT"):
        tags["ae_experiment"] = os.environ["LOBITHNN_AE_EXPERIMENT"]
      mlflow.set_tags(tags)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      print(f"[mlflow disabled] {exc}", flush=True)
      self.mlflow = None

  @property
  def run_id(self):
    return self.run.info.run_id if self.run else None

  def _safe(self, fn, *a, **k):
    if self.mlflow is None:
      return
    try:
      fn(*a, **k)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      print(f"[mlflow warning] {exc}", flush=True)

  def log_epoch(self, epoch, values):
    self._safe(self.mlflow.log_metrics if self.mlflow else None,
               {k: float(v) for k, v in values.items()}, step=epoch)

  def log_params(self, params):
    self._safe(self.mlflow.log_params if self.mlflow else None,
               {k: str(v)[:500] for k, v in params.items()})

  def log_metrics(self, metrics):
    clean = {k: float(v) for k, v in metrics.items()
             if isinstance(v, (int, float, bool, np.floating)) and math.isfinite(float(v))}
    self._safe(self.mlflow.log_metrics if self.mlflow else None, clean)

  def log_tags(self, tags):
    self._safe(self.mlflow.set_tags if self.mlflow else None, {k: str(v) for k, v in tags.items()})

  def log_artifact(self, path, sub=None):
    self._safe(self.mlflow.log_artifact if self.mlflow else None, str(path), sub)

  def end(self, status="FINISHED"):
    if self.mlflow is not None:
      self._safe(self.mlflow.end_run, status)


def plot_curves(hist: dict, info: dict, path: Path, title: str = "") -> None:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  ep = np.arange(1, len(hist["val_mae"]) + 1)
  c_train, c_val = "#257de0", "#f47230"
  fig, axes = plt.subplots(1, 2, figsize=(11, 4))
  axes[0].plot(ep, hist["train_loss"], color=c_train, lw=2, label="train (eval mode)")
  axes[0].plot(ep, hist["val_loss"], color=c_val, lw=2, label="validation")
  axes[0].set_title("Candidate training loss (scaled)", loc="left")
  axes[0].set_yscale("log")
  axes[1].plot(ep, hist["train_mae"], color=c_train, lw=2, label="train (eval mode)")
  axes[1].plot(ep, hist["val_mae"], color=c_val, lw=2, label="validation")
  axes[1].set_title("MAE [m3/s]", loc="left")
  for ax in axes:
    ax.axvline(info["best_epoch"], color="#8c8c8c", ls="--", lw=1, label="restored best epoch")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
    ax.legend()
  fig.suptitle(title or f"stop={info['stop_reason']} best_epoch={info['best_epoch']}")
  fig.tight_layout()
  fig.savefig(path, dpi=110)
  plt.close(fig)


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------
def run(program_path: str, settings: RunSettings) -> dict:
  """Train + score one candidate. Returns a JSON-serialisable result dict."""
  import torch

  t_start = time.time()
  device = torch.device(settings.device or ("cuda" if torch.cuda.is_available() else "cpu"))
  print(f"device={device} phase={settings.phase} seed={settings.seed} "
        f"stride={settings.train_stride} budget={settings.time_budget_s}", flush=True)
  tracker = Tracker(settings, program_path)
  result: dict[str, Any] = {"ok": False, "phase": settings.phase, "mlflow_run_id": tracker.run_id}
  try:
    set_seeds(settings.seed, torch)
    cand = load_candidate(program_path)

    df_sel = load_frame(settings)
    frames = split_frames(df_sel, settings.phase)
    # scaler fitted on train only (utils._data_scaling)
    tr_s, va_s, ev_s, scaler = utils._data_scaling(frames["train"], frames["val"], frames["eval"])
    var_tot = df_sel.shape[1]
    q_std = float(scaler.scale_[-1])

    ws_train = WindowSet(tr_s, device, torch)
    ws_val = WindowSet(va_s, device, torch)
    # The evaluation period is only materialised after training finishes.
    set_seeds(settings.seed, torch)
    model, hist, info = train_candidate(cand, ws_train, ws_val, settings, q_std, torch,
                                        log_epoch=tracker.log_epoch)
    diag = diagnose(hist, info)

    # free training windows / cached GPU memory before scoring (lower peak RAM)
    del ws_train, ws_val
    gc.collect()
    if device.type == "cuda":
      torch.cuda.empty_cache()
    ws_eval = WindowSet(ev_s, device, torch)
    pred = _predict(model, ws_eval, ws_eval.valid_x_t, 1024, torch)
    if not np.isfinite(pred).all():
      raise CandidateError("Non-finite predictions on the evaluation period")
    sc = score_period(pred, ws_eval, frames["eval"], scaler, var_tot)
    pl = sc["per_lead"]
    if not np.isfinite(pl["mae"]).all():
      raise CandidateError("Non-finite MAE vector")

    mean_mae = float(np.mean(pl["mae"]))
    mean_abs_bias = float(np.mean(np.abs(pl["bias"])))
    tau = settings.bias_tau
    score, penalty = compute_score(mean_mae, mean_abs_bias, tau, settings.bias_lambda)
    ev = PERIODS[settings.phase]["eval_name"]
    metrics = {
        "score": score,
        f"mean_mae_{ev}": mean_mae,
        f"mean_abs_bias_{ev}": mean_abs_bias,
        f"mean_bias_{ev}": float(np.mean(pl["bias"])),
        "bias_penalty": penalty,
        f"mean_nse_{ev}": float(np.nanmean(pl["nse"])),
        f"mean_kge_{ev}": float(np.nanmean(pl["kge"])),
        f"persistence_mean_mae_{ev}": float(np.mean(pl["persistence_mae"])),
        f"skill_vs_persistence_{ev}": 1.0 - mean_mae / float(np.mean(pl["persistence_mae"])),
        **{f"{k}_{ev}": v for k, v in mae_bands(pl["mae"]).items()},
        **{f"{k}_{ev}": v for k, v in sc["regime"].items() if not isinstance(v, list)},
        f"{ev}_over_val_mae": mean_mae / diag["val_mae_at_best"] if diag["val_mae_at_best"] else float("nan"),
    }
    result.update({
        "ok": True,
        "eval_period": ev,
        "metrics": metrics,
        "per_lead": pl,
        "regime": sc["regime"],
        "training": info,
        "diagnostics": diag,
        "history": hist,
        "bias_tau": tau,
        "wall_time_s": time.time() - t_start,
    })

    tracker.log_params({k: v for k, v in info.items() if k != "config"} | {
        f"cfg_{k}": v for k, v in info["config"].items()} | {"bias_tau": tau})
    tracker.log_metrics(metrics | {k: v for k, v in diag.items()}
                        | {"best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"],
                           "train_time_s": info["train_time_s"], "n_params": info["n_params"]})
    tracker.log_tags({"stop_reason": info["stop_reason"],
                      "overfit_flag": diag["overfit_flag"],
                      "undertrained_flag": diag["undertrained_flag"]})
    with tempfile.TemporaryDirectory() as td:
      tdp = Path(td)
      plot_curves(hist, info, tdp / "learning_curves.png")
      tracker.log_artifact(tdp / "learning_curves.png", "plots")
      pd.DataFrame({"lead_time": np.arange(1, HORIZON + 1), **pl}).to_csv(
          tdp / "per_lead_metrics.csv", index=False)
      tracker.log_artifact(tdp / "per_lead_metrics.csv", "metrics")
      pd.DataFrame(hist).rename_axis("epoch").to_csv(tdp / "history.csv")
      tracker.log_artifact(tdp / "history.csv", "metrics")
      if settings.save_model:
        torch.save(model.state_dict(), tdp / "model_state_dict.pt")
        tracker.log_artifact(tdp / "model_state_dict.pt", "model")
        np.save(tdp / "pred_m3s.npy", sc["pred_bs"])
        np.save(tdp / "obs_m3s.npy", sc["y_bs"])
        tracker.log_artifact(tdp / "pred_m3s.npy", "predictions")
        tracker.log_artifact(tdp / "obs_m3s.npy", "predictions")
    tracker.end("FINISHED")
    print(f"RESULT score={score:.3f} mean_mae_{ev}={mean_mae:.3f} |bias|={mean_abs_bias:.3f} "
          f"penalty={penalty:.3f} best_epoch={info['best_epoch']}/{info['epochs_run']} "
          f"stop={info['stop_reason']} overfit={diag['overfit_flag']} "
          f"undertrained={diag['undertrained_flag']}", flush=True)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    oom = "out of memory" in str(exc).lower()
    result.update({
        "ok": False,
        "error": ("CUDA out of memory (4 GB GPU): reduce model size or batch_size. " if oom else "")
        + f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-4000:],
        "wall_time_s": time.time() - t_start,
    })
    tracker.log_tags({"error": str(exc)[:250]})
    tracker.end("FAILED")
    print(f"FAILED: {result['error']}", flush=True)
  return result


def settings_from_env(phase: str | None = None, seed: int | None = None) -> RunSettings:
  phase = phase or os.environ.get("LOBITHNN_PHASE", "evolution")
  cal = load_calibration()
  s = RunSettings(phase=phase)
  s.seed = int(seed if seed is not None else os.environ.get("LOBITHNN_SEED", 2255))
  default_stride = 3 if phase == "evolution" else 1
  s.train_stride = int(os.environ.get("LOBITHNN_TRAIN_STRIDE", default_stride))
  budget = os.environ.get("LOBITHNN_TIME_BUDGET_S") or (
      cal.get("time_budget_s") if phase == "evolution" else None)
  s.time_budget_s = float(budget) if budget else None
  tau = os.environ.get("LOBITHNN_BIAS_TAU") or cal.get("bias_tau")
  s.bias_tau = float(tau) if tau not in (None, "", "none") else None
  if os.environ.get("LOBITHNN_MAX_EPOCHS"):
    s.max_epochs_override = int(os.environ["LOBITHNN_MAX_EPOCHS"])
  if os.environ.get("LOBITHNN_PATIENCE_CAP"):
    s.patience_cap = int(os.environ["LOBITHNN_PATIENCE_CAP"])
  s.synthetic = os.environ.get("LOBITHNN_SYNTHETIC", "") in ("1", "true", "yes")
  s.mlflow = os.environ.get("LOBITHNN_MLFLOW", "1") not in ("0", "false", "no")
  s.device = os.environ.get("LOBITHNN_DEVICE") or None
  s.save_model = phase == "final" or os.environ.get("LOBITHNN_SAVE_MODEL", "") == "1"
  if phase == "parity":
    s.monitor = "val_loss"
    s.patience_cap = 30
  return s


def _json_default(o):
  if isinstance(o, (np.floating, np.integer)):
    return o.item()
  if isinstance(o, np.ndarray):
    return o.tolist()
  return str(o)


def _sanitize(o):
  """Replace NaN/Inf with None so the JSON is strictly valid."""
  if isinstance(o, float):
    return o if math.isfinite(o) else None
  if isinstance(o, dict):
    return {k: _sanitize(v) for k, v in o.items()}
  if isinstance(o, (list, tuple)):
    return [_sanitize(v) for v in o]
  return o


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--program", required=True)
  ap.add_argument("--output", required=True)
  ap.add_argument("--phase", default=None, choices=["evolution", "final", "parity"])
  ap.add_argument("--seed", type=int, default=None)
  args = ap.parse_args()
  settings = settings_from_env(args.phase, args.seed)
  res = run(args.program, settings)
  res = json.loads(json.dumps(res, default=_json_default))
  Path(args.output).write_text(json.dumps(_sanitize(res)), encoding="utf-8")


if __name__ == "__main__":
  main()
