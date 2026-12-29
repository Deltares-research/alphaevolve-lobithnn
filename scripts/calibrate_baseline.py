"""Calibrate the evolution evaluation before launching AlphaEvolve.

Runs (all logged to MLflow experiment lobithnn/calibration):
  A. seed program as evaluated during evolution (stride 3, its own 30 epochs /
     patience 10), 3 seeds            -> score noise sigma, bias sigma, time
  B. seed with max_epochs=100, patience=15, 1 seed -> were 30 epochs enough?
  C. seed at stride 1, 1 seed          -> fidelity check of stride 3

Writes results/calibration.json + results/calibration.md with the PROPOSED
bias guardrail tau and time budget. Copy the agreed values to
experiment/calibration.json to activate them for evolution.

  uv run python scripts/calibrate_baseline.py [--only A,B,C]
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiment"))
import harness  # noqa: E402

SEED_PROG = REPO / "experiment" / "initial_program.py"
SEEDS = [2255, 1, 2]
TAU_FLOOR = 5.0  # m3/s; prevents a hair-trigger penalty if seed noise is tiny


def variant(name: str, replace: dict[str, str]) -> Path:
  src = SEED_PROG.read_text(encoding="utf-8")
  for a, b in replace.items():
    assert a in src, a
    src = src.replace(a, b)
  out = REPO / "runs" / "calibration" / f"{name}.py"
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(src, encoding="utf-8")
  return out


def one(prog: Path, seed: int, label: str, stride: int = 3) -> dict:
  s = harness.settings_from_env("evolution", seed)
  s.train_stride = stride
  s.time_budget_s = None
  s.bias_tau = None
  s.mlflow_experiment = "lobithnn/calibration"
  s.tags = {"calibration": label}
  print(f"\n=== {label} seed={seed} stride={stride} ===", flush=True)
  r = harness.run(str(prog), s)
  if not r["ok"]:
    raise RuntimeError(r["error"])
  m, t, d = r["metrics"], r["training"], r["diagnostics"]
  return {"label": label, "seed": seed, "stride": stride,
          "mae": m["mean_mae_selection"], "abs_bias": m["mean_abs_bias_selection"],
          "bias": m["mean_bias_selection"], "nse": m["mean_nse_selection"],
          "persistence_mae": m["persistence_mean_mae_selection"],
          "train_time_s": t["train_time_s"], "epochs_run": t["epochs_run"],
          "best_epoch": t["best_epoch"], "stop_reason": t["stop_reason"],
          "s_per_epoch": t["train_time_s"] / t["epochs_run"],
          "overfit": d["overfit_flag"], "undertrained": d["undertrained_flag"],
          "val_mae_curve": r["history"]["val_mae"], "train_mae_curve": r["history"]["train_mae"],
          "mlflow_run_id": r["mlflow_run_id"]}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--only", default="A,B,C")
  args = ap.parse_args()
  only = set(args.only.split(","))
  out_json = REPO / "results" / "calibration.json"
  runs = json.loads(out_json.read_text())["runs"] if out_json.is_file() else []
  runs = [r for r in runs if r["label"][0] not in only]

  if "A" in only:
    for sd in SEEDS:
      runs.append(one(SEED_PROG, sd, "A_seed_stride3"))
  if "B" in only:
    long_prog = variant("seed_100ep", {'"max_epochs": 30': '"max_epochs": 100', '"patience": 10': '"patience": 15'})
    runs.append(one(long_prog, SEEDS[0], "B_seed_100ep_stride3"))
  if "C" in only:
    runs.append(one(SEED_PROG, SEEDS[0], "C_seed_stride1", stride=1))

  a = [r for r in runs if r["label"].startswith("A")]
  prop = {}
  if a:
    maes = [r["mae"] for r in a]
    biases = [r["abs_bias"] for r in a]
    sd_mae = statistics.stdev(maes) if len(maes) > 1 else float("nan")
    sd_bias = statistics.stdev(biases) if len(biases) > 1 else float("nan")
    tau = max(TAU_FLOOR, statistics.mean(biases) + 3 * sd_bias)
    b = [r for r in runs if r["label"].startswith("B")]
    # time to converge of the longest-converging seed-type run, x3
    conv = [r["s_per_epoch"] * r["best_epoch"] for r in a + b]
    budget = 3 * max(conv)
    prop = {"seed_mae_mean": statistics.mean(maes), "seed_mae_sd": sd_mae,
            "seed_abs_bias_mean": statistics.mean(biases), "seed_abs_bias_sd": sd_bias,
            "proposed_bias_tau": round(tau, 2), "proposed_time_budget_s": round(budget / 60) * 60,
            "persistence_mae": a[0]["persistence_mae"]}
  out_json.write_text(json.dumps({"runs": runs, "proposal": prop}, indent=1), encoding="utf-8")

  lines = ["# Calibration of the evolution evaluation", "",
           "Evaluation period: selection 2016-2018 (train 1997-2012, val 2013-2015).", "",
           "| run | seed | stride | mean MAE | mean abs bias | mean bias | NSE | epochs (best/run) | stop | s/epoch | overfit | undertrained |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for r in runs:
    lines.append(f"| {r['label']} | {r['seed']} | {r['stride']} | {r['mae']:.2f} | {r['abs_bias']:.2f} | "
                 f"{r['bias']:+.2f} | {r['nse']:.4f} | {r['best_epoch']}/{r['epochs_run']} | {r['stop_reason']} | "
                 f"{r['s_per_epoch']:.1f} | {r['overfit']} | {r['undertrained']} |")
  if prop:
    lines += ["", f"Persistence mean MAE (selection): {prop['persistence_mae']:.2f} m3/s", "",
              f"Seed score noise: MAE {prop['seed_mae_mean']:.2f} +/- {prop['seed_mae_sd']:.2f} m3/s (sd over {len(a)} seeds)",
              f"Seed |bias|: {prop['seed_abs_bias_mean']:.2f} +/- {prop['seed_abs_bias_sd']:.2f} m3/s", "",
              f"**Proposed bias guardrail tau** = max({TAU_FLOOR}, mean + 3 sd) = **{prop['proposed_bias_tau']} m3/s**",
              f"**Proposed time budget** = 3 x time-to-best-epoch = **{prop['proposed_time_budget_s']} s**"]
  (REPO / "results" / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
