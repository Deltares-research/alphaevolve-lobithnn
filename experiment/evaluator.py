"""AlphaEvolve evaluator for LobithNN (stdlib only).

The `ae` CLI copies this file into a temporary workspace and runs it with its
own interpreter (which has no torch), as:

    python evaluator.py --output-file <path> --program-dir <workspace>

This shim therefore:
  1. locates the repository (env LOBITHNN_REPO, else searches upwards),
  2. copies the candidate initial_program.py into <repo>/runs/<run-id>/,
  3. runs the TRUSTED repository copy of experiment/harness.py with the
     project venv (<repo>/.venv) on the GPU, in a fresh process,
  4. converts the harness JSON into the AlphaEvolve result format.

Candidate-bundled copies of harness.py / utils.py are ignored.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

PRIMARY_METRIC = "neg_guarded_mae"
DEFAULT_TIMEOUT_SECONDS = 1800


def find_repo() -> Path:
  env = os.environ.get("LOBITHNN_REPO")
  if env and (Path(env) / "experiment" / "harness.py").is_file():
    return Path(env).resolve()
  for start in (Path(__file__).resolve().parent, Path.cwd()):
    for cand in (start, *start.parents):
      if (cand / "experiment" / "harness.py").is_file() and (cand / "pyproject.toml").is_file():
        return cand
  raise FileNotFoundError(
      "Cannot locate the alphaevolve-lobithnn repo. Set LOBITHNN_REPO to its path.")


def find_python(repo: Path) -> str:
  env = os.environ.get("LOBITHNN_PYTHON")
  if env:
    return env
  for rel in (".venv/Scripts/python.exe", ".venv/bin/python"):
    p = repo / rel
    if p.is_file():
      return str(p)
  raise FileNotFoundError(f"No venv python in {repo}/.venv; run `uv sync` in the repo.")


def _failure(error: str, tb: str | None = None, log_tail: str = "") -> dict[str, Any]:
  insights = [{"label": "error", "text": error[:4000]}]
  if tb:
    insights.append({"label": "traceback", "text": tb[-4000:]})
  if log_tail:
    insights.append({"label": "stdout", "text": log_tail[-3000:]})
  return {"score": None, "insights": insights}


def _finite(x: Any) -> bool:
  try:
    return math.isfinite(float(x))
  except (TypeError, ValueError):
    return False


def _fmt_list(values, digits=1) -> str:
  return ",".join("nan" if v is None else f"{float(v):.{digits}f}" for v in values)


def to_ae_result(res: dict[str, Any], log_tail: str = "") -> dict[str, Any]:
  """Convert the harness result JSON into {score, scores, insights}."""
  if not res.get("ok"):
    return _failure(res.get("error", "unknown failure"), res.get("traceback"), log_tail)
  m = res["metrics"]
  ev = res.get("eval_period", "selection")
  score = m.get("score")
  if not _finite(score):
    return _failure(f"Non-finite score: {score}", log_tail=log_tail)

  scores = [{"metric": PRIMARY_METRIC, "score": float(score)}]
  for name, key in (
      (f"neg_mean_mae_{ev}", f"mean_mae_{ev}"),
      (f"neg_mean_abs_bias_{ev}", f"mean_abs_bias_{ev}"),
      ("neg_mae_short", f"mae_short_{ev}"),
      ("neg_mae_mid", f"mae_mid_{ev}"),
      ("neg_mae_long", f"mae_long_{ev}"),
  ):
    if _finite(m.get(key)):
      scores.append({"metric": name, "score": -float(m[key])})

  pl, tr, dg, rg = res["per_lead"], res["training"], res["diagnostics"], res.get("regime", {})
  h = res.get("history", {})
  summary = (
      f"{ev} period: mean MAE {m[f'mean_mae_{ev}']:.2f} m3/s, mean |bias| "
      f"{m[f'mean_abs_bias_{ev}']:.2f} m3/s (signed {m[f'mean_bias_{ev}']:+.2f}), "
      f"bias penalty {m['bias_penalty']:.2f} (tau={res.get('bias_tau')}), "
      f"NSE {m.get(f'mean_nse_{ev}', float('nan')):.4f}, KGE {m.get(f'mean_kge_{ev}', float('nan')):.4f}, "
      f"persistence MAE {m[f'persistence_mean_mae_{ev}']:.2f} "
      f"(skill vs persistence {m[f'skill_vs_persistence_{ev}']:+.3f}). "
      f"Bands MAE short/mid/long: {m[f'mae_short_{ev}']:.2f}/{m[f'mae_mid_{ev}']:.2f}/"
      f"{m[f'mae_long_{ev}']:.2f}."
  )
  training = (
      f"n_params={tr['n_params']}, batch={tr['batch_size']}, epochs_run={tr['epochs_run']}"
      f"/{tr['max_epochs']}, best_epoch={tr['best_epoch']}, stop_reason={tr['stop_reason']}, "
      f"train_time={tr['train_time_s']:.0f}s "
      f"({tr['train_time_s'] / max(tr['epochs_run'], 1):.1f}s/epoch), "
      f"train windows={tr['n_train_windows']}"
  )
  diag = (
      f"overfit_flag={dg['overfit_flag']} (loss curve {dg['overfit_loss_curve']}, "
      f"MAE curve {dg['overfit_mae_curve']}), undertrained_flag={dg['undertrained_flag']}, "
      f"train MAE at best {dg['train_mae_at_best']:.2f}, val MAE at best {dg['val_mae_at_best']:.2f}, "
      f"val/train {dg['val_over_train_mae']:.3f}, {ev}/val {m.get(f'{ev}_over_val_mae', float('nan')):.3f}"
  )
  regime = ", ".join(f"{k}={v:.1f}" for k, v in rg.items() if isinstance(v, (int, float)))
  insights = [
      {"label": "summary", "text": summary},
      {"label": "training", "text": training},
      {"label": "overfitting_diagnostics", "text": diag},
      {"label": "mae_per_lead_m3s", "text": _fmt_list(pl["mae"])},
      {"label": "bias_per_lead_m3s", "text": _fmt_list(pl["bias"])},
      {"label": "persistence_mae_per_lead_m3s", "text": _fmt_list(pl["persistence_mae"])},
      {"label": "flow_regime_bias_mae", "text": regime},
      {"label": "curve_train_mae", "text": _fmt_list(h.get("train_mae", []))},
      {"label": "curve_val_mae", "text": _fmt_list(h.get("val_mae", []))},
      {"label": "curve_train_loss", "text": _fmt_list(h.get("train_loss", []), 5)},
      {"label": "curve_val_loss", "text": _fmt_list(h.get("val_loss", []), 5)},
      {"label": "mlflow_run_id", "text": str(res.get("mlflow_run_id"))},
  ]
  if log_tail:
    insights.append({"label": "stdout", "text": log_tail[-1500:]})
  return {"score": float(score), "scores": scores, "insights": insights}


def run_harness(program_path: Path, timeout_seconds: int, phase: str | None = None,
                seed: int | None = None) -> tuple[dict[str, Any], str]:
  repo = find_repo()
  python = find_python(repo)
  run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
  run_dir = repo / "runs" / run_id
  run_dir.mkdir(parents=True, exist_ok=True)
  prog = run_dir / "initial_program.py"
  shutil.copy(program_path, prog)
  out = run_dir / "result.json"
  log = run_dir / "train.log"
  cmd = [python, "-u", str(repo / "experiment" / "harness.py"), "--program", str(prog),
         "--output", str(out)]
  if phase:
    cmd += ["--phase", phase]
  if seed is not None:
    cmd += ["--seed", str(seed)]
  env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
  env["PYTHONIOENCODING"] = "utf-8"
  with open(log, "w", encoding="utf-8") as fh:
    try:
      proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(run_dir),
                            env=env, timeout=timeout_seconds, check=False)
      rc = proc.returncode
    except subprocess.TimeoutExpired:
      rc = None
  tail = log.read_text(encoding="utf-8", errors="replace")[-4000:]
  if rc is None:
    return {"ok": False, "error": f"Evaluation timed out after {timeout_seconds}s (run {run_id})"}, tail
  if not out.is_file():
    return {"ok": False, "error": f"Harness exited with code {rc} without a result (run {run_id})"}, tail
  res = json.loads(out.read_text(encoding="utf-8"))
  res["run_dir"] = str(run_dir)
  return res, tail


def evaluate_program(code: str, timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS) -> dict[str, Any]:
  """Evaluate candidate source code; returns the AlphaEvolve result dict."""
  with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "initial_program.py"
    p.write_text(code, encoding="utf-8")
    try:
      res, tail = run_harness(p, timeout_seconds)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _failure(f"Evaluator error: {type(exc).__name__}: {exc}")
  return to_ae_result(res, tail)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--output-file", required=True)
  ap.add_argument("--program-dir", required=True)
  ap.add_argument("--timeout-seconds", type=int,
                  default=int(os.environ.get("LOBITHNN_TIMEOUT", DEFAULT_TIMEOUT_SECONDS)))
  args = ap.parse_args()
  code = (Path(args.program_dir) / "initial_program.py").read_text(encoding="utf-8")
  result = evaluate_program(code, args.timeout_seconds)
  Path(args.output_file).write_text(json.dumps(result), encoding="utf-8")
  print(json.dumps({k: v for k, v in result.items() if k != "insights"}))
  sys.stdout.flush()


if __name__ == "__main__":
  main()
