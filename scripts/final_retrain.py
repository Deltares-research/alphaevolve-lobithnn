"""Final evaluation on the held-out TEST period (2019-2021).

Retrains each program (seed + top-K evolved) with the 'final' split
(train 1997-2015 at stride 1, val 2016-2018 for early stopping, no time
budget) for several seeds and scores ONCE on the test period. Logged to MLflow
experiment lobithnn/final with the model state_dict and predictions.

  uv run python scripts/final_retrain.py --programs results/programs/*.py \
      --seeds 2255,1,2 --output results/final_results.json

Program files are named <label>.py (e.g. seed.py, prog-xyz.py).
"""

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiment"))
import harness  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--programs", nargs="+", required=True)
  ap.add_argument("--seeds", default="2255,1,2")
  ap.add_argument("--output", default=str(REPO / "results" / "final_results.json"))
  args = ap.parse_args()
  progs = [Path(p) for pat in args.programs for p in sorted(glob.glob(pat))]
  seeds = [int(s) for s in args.seeds.split(",")]
  out_path = Path(args.output)
  done = json.loads(out_path.read_text()) if out_path.is_file() else []
  have = {(d["program"], d["seed"]) for d in done}
  for prog in progs:
    for seed in seeds:
      if (prog.stem, seed) in have:
        continue
      s = harness.settings_from_env("final", seed)
      s.time_budget_s = None
      s.mlflow_experiment = "lobithnn/final"
      s.tags = {"program": prog.stem}
      r = harness.run(str(prog), s)
      rec = {"program": prog.stem, "seed": seed, "ok": r["ok"]}
      if r["ok"]:
        rec.update({"metrics": r["metrics"], "per_lead": r["per_lead"], "regime": r["regime"],
                    "training": {k: v for k, v in r["training"].items() if k != "config"},
                    "diagnostics": r["diagnostics"], "history": r["history"],
                    "mlflow_run_id": r["mlflow_run_id"]})
      else:
        rec["error"] = r["error"]
      done.append(rec)
      out_path.write_text(json.dumps(done, indent=1), encoding="utf-8")

  print("\n| program | n | test MAE mean±sd | mean |bias| | NSE | persistence MAE |")
  print("|---|---|---|---|---|---|")
  for name in dict.fromkeys(d["program"] for d in done):
    rs = [d for d in done if d["program"] == name and d["ok"]]
    if not rs:
      continue
    mae = [d["metrics"]["mean_mae_test"] for d in rs]
    sd = statistics.stdev(mae) if len(mae) > 1 else 0.0
    print(f"| {name} | {len(rs)} | {statistics.mean(mae):.2f} ± {sd:.2f} | "
          f"{statistics.mean(d['metrics']['mean_abs_bias_test'] for d in rs):.2f} | "
          f"{statistics.mean(d['metrics']['mean_nse_test'] for d in rs):.4f} | "
          f"{rs[0]['metrics']['persistence_mean_mae_test']:.2f} |")


if __name__ == "__main__":
  main()
