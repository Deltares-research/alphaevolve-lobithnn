import json
import math

import evaluator
from conftest import TINY_PROGRAM


def test_failure_format():
  r = evaluator.to_ae_result({"ok": False, "error": "boom", "traceback": "tb"})
  assert r["score"] is None
  assert r["insights"][0] == {"label": "error", "text": "boom"}


def test_end_to_end_tiny_candidate():
  r = evaluator.evaluate_program(TINY_PROGRAM, timeout_seconds=600)
  assert r["score"] is not None, r["insights"]
  assert math.isfinite(r["score"])
  assert r["scores"][0]["metric"] == evaluator.PRIMARY_METRIC
  assert r["scores"][0]["score"] == r["score"]
  names = [s["metric"] for s in r["scores"]]
  assert "neg_mean_mae_selection" in names and "neg_mean_abs_bias_selection" in names
  labels = {i["label"] for i in r["insights"]}
  assert {"summary", "overfitting_diagnostics", "bias_per_lead_m3s", "curve_val_mae"} <= labels
  json.dumps(r, allow_nan=False)  # strictly valid JSON


def test_syntax_error_candidate():
  r = evaluator.evaluate_program("def build_model(:\n  pass\n", timeout_seconds=300)
  assert r["score"] is None
  assert "SyntaxError" in r["insights"][0]["text"]
