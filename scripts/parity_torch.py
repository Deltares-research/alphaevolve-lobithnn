"""PyTorch port parity run with the ORIGINAL notebook recipe and split.

Same split as the notebook (pre-2019 70/30 train/val, test 2019-2021),
stride 1, 30 epochs, patience 30, early stopping/checkpoint on val loss (MSE).
Compare with scripts/parity_tf.py -> results/parity.md.

  uv run python scripts/parity_torch.py [--seeds 2255,1,2]
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiment"))
import harness  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--seeds", default="2255")
  args = ap.parse_args()
  src = (REPO / "experiment" / "initial_program.py").read_text(encoding="utf-8")
  # notebook recipe: fixed 30 epochs, patience 30
  src = src.replace('"max_epochs": 100', '"max_epochs": 30').replace('"patience": 15', '"patience": 30')
  prog = REPO / "runs" / "parity" / "seed_patience30.py"
  prog.parent.mkdir(parents=True, exist_ok=True)
  prog.write_text(src, encoding="utf-8")
  out = []
  for seed in [int(s) for s in args.seeds.split(",")]:
    s = harness.settings_from_env("parity", seed)
    s.mlflow_experiment = "lobithnn/parity"
    s.bias_tau = None
    r = harness.run(str(prog), s)
    if not r["ok"]:
      raise RuntimeError(r["error"])
    m = r["metrics"]
    out.append({"seed": seed, "mean_mae_test": m["mean_mae_test"],
                "mean_abs_bias_test": m["mean_abs_bias_test"], "mean_bias_test": m["mean_bias_test"],
                "mean_nse_test": m["mean_nse_test"], "persistence_mae_test": m["persistence_mean_mae_test"],
                "best_epoch": r["training"]["best_epoch"], "train_time_s": r["training"]["train_time_s"],
                "mae_per_lead": r["per_lead"]["mae"], "bias_per_lead": r["per_lead"]["bias"],
                "history": r["history"], "mlflow_run_id": r["mlflow_run_id"]})
  (REPO / "results" / "parity_torch.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
  for o in out:
    print(f"seed {o['seed']}: test MAE {o['mean_mae_test']:.2f} |bias| {o['mean_abs_bias_test']:.2f} "
          f"best epoch {o['best_epoch']} ({o['train_time_s'] / 60:.1f} min)")


if __name__ == "__main__":
  main()
