# Parity check: PyTorch port vs the original Keras notebook

**Purpose:** verify that the PyTorch rewrite reproduces the original LobithNN model. This check only
validates the port. It is not part of the experiment results.

**Recipe (identical in both runs):** the notebook settings.

| Setting | Value |
|---|---|
| Model | LSTM(256) → Dropout(0.1) → Dense(48) |
| Loss / optimiser | MSE, Adam |
| Learning-rate schedule | 1e-3 → 5e-4 → 1e-4 |
| Training | batch 256, 30 epochs, checkpoint on validation loss |
| Data split | pre-2019 data split 70/30 into train/validation; test period 2019–2021 |
| Training windows | all (stride 1) |
| Random seed | 2255 |

| | TensorFlow 2.18 (WSL2, GPU) | PyTorch 2.11 (Windows, GPU) |
|---|---|---|
| Test mean MAE [m³/s] | 27.00 | 25.50 (−5.6%) |
| Test mean bias [m³/s] | +8.01 | +6.05 |
| Test mean NSE | 0.9975 | 0.9977 |
| MAE at lead 1 / 6 / 24 / 48 h | 12.3 / 14.0 / 24.0 / 51.6 | 10.8 / 13.1 / 23.0 / 48.5 |
| Correlation of MAE across lead times | – | 0.999 |
| Best epoch (of 30) | 24 | 28 |
| Final validation loss (MSE, scaled) | 0.00146 | 0.00143 |
| Training time | 26.4 min | 11.4 min |

Persistence (last observed discharge) scores 93.97 m³/s test MAE.

**Verdict: the port is correct.**

- Mean MAE differs by 5.6%, inside the 5–10% acceptance band.
- The difference is also within the single-seed noise of this model (about ±2–3 m³/s; see `pilot_review.md`).
- MAE by lead time, validation loss and the sign of the bias all match.

The remaining differences are expected between frameworks:
- weight initialisation (Keras uses Glorot/orthogonal with forget-gate bias 1; PyTorch uses uniform);
- the LSTM bias parameterisation;
- random-number streams.

Logs and data:
- Logs: `logs/parity_tf_gpu.log`, `logs/parity_torch.log`.
- Raw results: `parity_tf.json`, `parity_torch.json`.
- The earlier CPU attempts (`logs/parity_tf_attempt1_killed.log`, `logs/parity_tf.log`) were stopped before finishing. Their training curves match the GPU run.
