"""TensorFlow reference run of the ORIGINAL LobithNN notebook recipe.

Replicates reference/tf_original/LobithNN_model_train_test_pipeline.ipynb
(LSTM(256)+Dropout(0.1)+Dense(48), MSE, Adam, LR 1e-3/5e-4/1e-4, 30 epochs,
batch 256, pre-2019 data split 70/30 train/val, test 2019-2021) and writes the
per-lead test metrics to results/parity_tf.json.

TensorFlow is NOT a dependency of this repo (no GPU on native Windows for
TF>=2.11). Run it in WSL2 with a tensorflow[and-cuda] venv (see README):

  TF_GPU_ALLOCATOR=cuda_malloc_async TF_FORCE_GPU_ALLOW_GROWTH=true \
      ~/venvs/tf-gpu/bin/python scripts/parity_tf.py [--epochs 30]
"""

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "reference" / "tf_original" / "src"))
import utils  # noqa: E402  original utils

import tensorflow as tf  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, ModelCheckpoint  # noqa: E402
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input  # noqa: E402
from tensorflow.keras.models import Model  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--epochs", type=int, default=30)
  ap.add_argument("--output", default=str(REPO / "results" / "parity_tf.json"))
  args = ap.parse_args()

  np.random.seed(2255)
  random.seed(1234)
  tf.random.set_seed(3426)

  df = pd.read_csv(REPO / "data" / "bfg_allstation_19810101_20220101.csv", index_col=0, parse_dates=True)
  df = df[df.index > "1997-01-01"]
  param = ["wesel_h", "dusseldorf_h", "koln_h", "andernach_h", "koblenz_h", "kaub_h", "lobith_q"]
  target = ["lobith_q"]
  T, L = 48, 240
  df_p = df.copy()
  df_p.loc[:, "lobith_q"] = utils._remove_peaks(df["lobith_q"].copy())
  df_sel = utils._prepare_dataset(df_p, param, target)
  tr, va, te = utils._data_split_fix_test_period(
      df_sel, 0.7, 0.3, ["2019-01-01 00:00:00", "2022-01-01 00:00:00"])
  tr_s, va_s, te_s, scaler = utils._data_scaling(tr, va, te)
  x_tra, y_tra = utils._create_sequence_handle_nan(tr_s, L, T)
  x_val, y_val = utils._create_sequence_handle_nan(va_s, L, T)
  x_te, y_te = utils._create_sequence(te_s, L, T)
  x_tra, x_val, x_te = (a.astype("float32") for a in (x_tra, x_val, x_te))
  print("train", x_tra.shape, tr.index[0], tr.index[-1])
  print("val", x_val.shape, va.index[0], va.index[-1])
  print("test", x_te.shape, flush=True)

  inp = Input(shape=(L, len(param)))
  x = LSTM(256, return_sequences=False)(inp)
  x = Dropout(0.1)(x)
  out = Dense(T)(x)
  model = Model(inp, out)
  model.compile(loss="mean_squared_error", optimizer=Adam(), metrics=["mean_squared_error"])

  def lr_schedule(epoch):
    return 1e-3 if epoch < 10 else (5e-4 if epoch < 20 else 1e-4)

  wfile = str(Path(tempfile.mkdtemp()) / "best.weights.h5")
  t0 = time.time()
  hist = model.fit(
      x_tra, y_tra, epochs=args.epochs, batch_size=256, shuffle=True, verbose=2,
      validation_data=(x_val, y_val),
      callbacks=[LearningRateScheduler(lr_schedule),
                 EarlyStopping(monitor="val_loss", patience=30, min_delta=1e-6),
                 ModelCheckpoint(wfile, save_best_only=True, monitor="val_loss", save_weights_only=True)])
  train_s = time.time() - t0
  model.load_weights(wfile)
  pred = model.predict(x_te, batch_size=1024, verbose=0)
  var_tot = len(param) + 1
  p_bs = utils._back_scale(pred, T, var_tot, scaler)
  y_bs = utils._back_scale(y_te, T, var_tot, scaler)
  m = utils.verification_metrics(utils._post_process(te, L, T, p_bs, y_bs))
  res = {
      "framework": f"tensorflow {tf.__version__}",
      "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
      "epochs": args.epochs,
      "train_time_s": train_s,
      "best_epoch": int(np.argmin(hist.history["val_loss"])) + 1,
      "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
      "mean_mae_test": float(m["MAE"].mean()),
      "mean_abs_bias_test": float(m["BIAS"].abs().mean()),
      "mean_bias_test": float(m["BIAS"].mean()),
      "mean_nse_test": float(m["NSE"].mean()),
      "mae_per_lead": [float(v) for v in m["MAE"]],
      "bias_per_lead": [float(v) for v in m["BIAS"]],
  }
  Path(args.output).parent.mkdir(parents=True, exist_ok=True)
  Path(args.output).write_text(json.dumps(res, indent=1), encoding="utf-8")
  print(f"TF reference: mean test MAE {res['mean_mae_test']:.2f} m3/s, "
        f"|bias| {res['mean_abs_bias_test']:.2f}, best epoch {res['best_epoch']}, {train_s / 60:.1f} min")


if __name__ == "__main__":
  main()
