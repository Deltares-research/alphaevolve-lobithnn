"""Figures + tables from results/final_results.json (test period 2019-2021).

  uv run python scripts/report_metrics.py [--input results/final_results.json]

Writes results/figures/*.png and results/final_table.md.
Program colours follow a fixed order (seed first), identical in every figure.
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"

plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "legend.frameon": False, "text.color": TEXT,
})


def group(records):
  out = {}
  for r in records:
    if r.get("ok"):
      out.setdefault(r["program"], []).append(r)
  # seed first, then the rest in input order
  names = sorted(out, key=lambda n: (n != "seed", list(out).index(n)))
  return {n: out[n] for n in names}


def colours(names):
  if len(names) > len(SERIES):
    raise SystemExit(f"{len(names)} programs > {len(SERIES)} palette slots: report fewer programs")
  return dict(zip(names, SERIES))


def per_lead_plot(groups, col, key, ylabel, title, path, zero_line=False, persistence=True):
  lead = np.arange(1, 49)
  fig, ax = plt.subplots(figsize=(8, 4.5))
  if persistence:
    p = groups[next(iter(groups))][0]["per_lead"]["persistence_mae"]
    ax.plot(lead, p, color=REF, lw=2, ls="--", label="persistence")
    ax.annotate("persistence", (48, p[-1]), xytext=(4, 0), textcoords="offset points",
                color=TEXT2, va="center", fontsize=9)
  if zero_line:
    ax.axhline(0, color=REF, lw=1)
  for name, rs in groups.items():
    arr = np.array([r["per_lead"][key] for r in rs])
    m = arr.mean(0)
    ax.plot(lead, m, color=col[name], lw=2, label=f"{name} (n={len(rs)})")
    if len(rs) > 1:
      ax.fill_between(lead, arr.min(0), arr.max(0), color=col[name], alpha=0.15, lw=0)
    if len(groups) <= 4:
      ax.annotate(name, (48, m[-1]), xytext=(4, 0), textcoords="offset points",
                  color=TEXT, va="center", fontsize=9)
  ax.set_xlabel("lead time [h]")
  ax.set_ylabel(ylabel)
  ax.set_title(title, loc="left", color=TEXT)
  ax.set_xlim(1, 48)
  ax.legend(loc="upper left", fontsize=9)
  fig.tight_layout()
  fig.savefig(path, dpi=130)
  plt.close(fig)


PER_LEAD_METRICS = [
    # key, panel title, y label, zero line, number format
    ("mae", "MAE", "MAE [m³/s]", False, "{:.2f}"),
    ("bias", "Bias (sim − obs)", "bias [m³/s]", True, "{:+.2f}"),
    ("nse", "NSE", "NSE [–]", False, "{:.4f}"),
    ("kge", "KGE", "KGE [–]", False, "{:.4f}"),
]
TABLE_LEADS = [1, 6, 12, 24, 36, 48]

# Manual follow-up variants (not produced by AlphaEvolve) -> programs to compare against in the appendix.
MANUAL_VARIANTS = {
    "prog-porcelain-bonobo-biasloss": ["seed", "prog-porcelain-bonobo", "prog-nano-panther"],
}


def metrics_grid_plot(groups, col, path):
  """2x2 small multiples: MAE, bias, NSE, KGE vs lead time (mean line, band = seed range)."""
  lead = np.arange(1, 49)
  fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
  for ax, (key, title, ylabel, zero, _) in zip(axes.ravel(), PER_LEAD_METRICS):
    if zero:
      ax.axhline(0, color=REF, lw=1)
    for name, rs in groups.items():
      arr = np.array([r["per_lead"][key] for r in rs])
      ax.plot(lead, arr.mean(0), color=col[name], lw=2, label=f"{name} (n={len(rs)})")
      if len(rs) > 1:
        ax.fill_between(lead, arr.min(0), arr.max(0), color=col[name], alpha=0.15, lw=0)
    ax.set_title(title, loc="left", color=TEXT)
    ax.set_ylabel(ylabel)
    ax.set_xlim(1, 48)
    ax.set_xticks([1, 6, 12, 24, 36, 48])
  for ax in axes[1]:
    ax.set_xlabel("lead time [h]")
  handles, labels = axes[0, 0].get_legend_handles_labels()
  fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9,
             bbox_to_anchor=(0.5, 0.955))
  fig.suptitle("Verification metrics per lead time, test 2019–2021 (line = mean, band = range over seeds)",
               x=0.01, ha="left", color=TEXT)
  fig.tight_layout(rect=(0, 0, 1, 0.92))
  fig.savefig(path, dpi=130)
  plt.close(fig)


def per_lead_tables(groups) -> str:
  """Markdown tables: each metric at selected lead times (mean over seeds; MAE also ± sd)."""
  out = []
  idx = [h - 1 for h in TABLE_LEADS]
  for key, title, ylabel, _, fmt in PER_LEAD_METRICS:
    out += [f"**{title}** {ylabel[ylabel.find('['):]}", "",
            "| program | " + " | ".join(f"{h} h" for h in TABLE_LEADS) + " |",
            "|---|" + "---|" * len(TABLE_LEADS)]
    for name, rs in groups.items():
      arr = np.array([r["per_lead"][key] for r in rs])[:, idx]
      cells = []
      for j in range(len(idx)):
        cell = fmt.format(arr[:, j].mean())
        if key == "mae" and len(rs) > 1:
          cell += f" ± {arr[:, j].std(ddof=1):.2f}"
        cells.append(cell)
      out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("")
  return "\n".join(out)


def regime_plot(groups, col, path):
  regimes = ["low", "mid", "high"]
  fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
  names = list(groups)
  for ax, rg in zip(axes, regimes):
    vals = [statistics.mean(r["regime"][f"bias_{rg}_flow"] for r in groups[n]) for n in names]
    y = np.arange(len(names))
    ax.barh(y, vals, color=[col[n] for n in names], height=0.6)
    ax.axvline(0, color=REF, lw=1)
    for yi, v in zip(y, vals):
      ax.annotate(f"{v:+.1f}", (v, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                  ha="left" if v >= 0 else "right", va="center", fontsize=9, color=TEXT)
    ax.set_title(f"{rg} flow", loc="left", color=TEXT)
    ax.margins(x=0.35)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
  axes[0].set_xlabel("mean bias [m³/s]  (sim − obs)")
  fig.suptitle("Bias by flow regime (terciles of observed discharge), test 2019–2021",
               x=0.01, ha="left", color=TEXT)
  fig.tight_layout()
  fig.savefig(path, dpi=130)
  plt.close(fig)


def curves_plot(groups, col, path):
  n = len(groups)
  fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.4), sharey=True, squeeze=False)
  for ax, (name, rs) in zip(axes[0], groups.items()):
    h = rs[0]["history"]
    ep = np.arange(1, len(h["val_mae"]) + 1)
    ax.plot(ep, h["train_mae"], color=col[name], lw=2, ls=":", label="train")
    ax.plot(ep, h["val_mae"], color=col[name], lw=2, label="validation")
    ax.axvline(rs[0]["training"]["best_epoch"], color=REF, lw=1, ls="--")
    ax.set_title(name, loc="left", color=TEXT, fontsize=10)
    ax.set_xlabel("epoch")
  axes[0][0].set_ylabel("MAE [m³/s] (eval mode)")
  axes[0][0].legend(fontsize=9)
  fig.suptitle("Learning curves of the final retrain (first seed); dashed = restored best epoch",
               x=0.01, ha="left", color=TEXT)
  fig.tight_layout()
  fig.savefig(path, dpi=130)
  plt.close(fig)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--input", default=str(REPO / "results" / "final_results.json"))
  args = ap.parse_args()
  all_groups = group(json.loads(Path(args.input).read_text()))
  # Manual (non-AlphaEvolve) variants are kept out of the main figures/tables and reported in
  # an appendix. They get the next palette slots so every program keeps one colour everywhere.
  groups = {k: v for k, v in all_groups.items() if k not in MANUAL_VARIANTS}
  manual = [k for k in all_groups if k in MANUAL_VARIANTS]
  col = colours(list(groups) + manual)
  fig_dir = REPO / "results" / "figures"
  fig_dir.mkdir(parents=True, exist_ok=True)
  for variant, compare in MANUAL_VARIANTS.items():
    if variant not in all_groups:
      continue
    sub = {k: all_groups[k] for k in compare + [variant] if k in all_groups}
    metrics_grid_plot(sub, col, fig_dir / f"appendix_{variant}_metrics_per_lead.png")
    regime_plot(sub, col, fig_dir / f"appendix_{variant}_bias_by_regime.png")
    (REPO / "results" / f"appendix_{variant}_per_lead_table.md").write_text(
        per_lead_tables(sub), encoding="utf-8")
  per_lead_plot(groups, col, "mae", "MAE [m³/s]",
                "MAE per lead time, test 2019–2021 (band = range over 3 seeds)",
                fig_dir / "test_mae_per_lead.png", persistence=False)
  per_lead_plot(groups, col, "bias", "bias [m³/s]  (sim − obs)", "Bias per lead time, test 2019–2021",
                fig_dir / "test_bias_per_lead.png", zero_line=True, persistence=False)
  per_lead_plot(groups, col, "nse", "NSE [–]", "NSE per lead time, test 2019–2021",
                fig_dir / "test_nse_per_lead.png", persistence=False)
  per_lead_plot(groups, col, "kge", "KGE [–]", "KGE per lead time, test 2019–2021",
                fig_dir / "test_kge_per_lead.png", persistence=False)
  metrics_grid_plot(groups, col, fig_dir / "test_metrics_per_lead.png")
  (REPO / "results" / "per_lead_table.md").write_text(per_lead_tables(groups), encoding="utf-8")
  regime_plot(groups, col, fig_dir / "test_bias_by_regime.png")
  curves_plot(groups, col, fig_dir / "final_learning_curves.png")

  rows = ["| program | seeds | test MAE (mean ± sd) | short 1–6 h | mid 7–24 h | long 25–48 h | mean bias | mean abs bias | NSE | KGE | skill vs persistence | overfit / undertrained |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
  for name, rs in groups.items():
    g = lambda k: [r["metrics"][k] for r in rs]  # noqa: E731
    mae = g("mean_mae_test")
    sd = statistics.stdev(mae) if len(mae) > 1 else 0.0
    flags = f"{sum(r['diagnostics']['overfit_flag'] for r in rs)} / {sum(r['diagnostics']['undertrained_flag'] for r in rs)}"
    rows.append(
        f"| {name} | {len(rs)} | {statistics.mean(mae):.2f} ± {sd:.2f} | "
        f"{statistics.mean(g('mae_short_test')):.2f} | {statistics.mean(g('mae_mid_test')):.2f} | "
        f"{statistics.mean(g('mae_long_test')):.2f} | {statistics.mean(g('mean_bias_test')):+.2f} | "
        f"{statistics.mean(g('mean_abs_bias_test')):.2f} | {statistics.mean(g('mean_nse_test')):.4f} | "
        f"{statistics.mean(g('mean_kge_test')):.4f} | {statistics.mean(g('skill_vs_persistence_test')):+.3f} | {flags} |")
  p = groups[next(iter(groups))][0]["metrics"]["persistence_mean_mae_test"]
  rows.append(f"| persistence | – | {p:.2f} | | | | | | | | 0 | |")
  (REPO / "results" / "final_table.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
  print("\n".join(rows))


if __name__ == "__main__":
  main()
