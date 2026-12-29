# Calibration of the evolution evaluation

Evaluation period: selection 2016-2018 (train 1997-2012, val 2013-2015).

| run | seed | stride | mean MAE | mean abs bias | mean bias | NSE | epochs (best/run) | stop | s/epoch | overfit | undertrained |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_seed_stride3 | 2255 | 3 | 28.09 | 11.34 | +11.34 | 0.9984 | 28/30 | max_epochs | 8.7 | False | False |
| A_seed_stride3 | 1 | 3 | 27.19 | 9.65 | +9.65 | 0.9984 | 30/30 | max_epochs | 8.8 | False | True |
| A_seed_stride3 | 2 | 3 | 27.07 | 5.81 | +5.81 | 0.9985 | 27/30 | max_epochs | 8.8 | False | False |
| B_seed_100ep_stride3 | 2255 | 3 | 25.21 | 5.85 | +5.85 | 0.9986 | 36/51 | early_stopping | 8.5 | True | False |
| C_seed_stride1 | 2255 | 1 | 25.29 | 6.48 | +6.47 | 0.9986 | 25/30 | max_epochs | 21.7 | True | False |

Persistence mean MAE (selection): 95.06 m3/s

Seed score noise: MAE 27.45 +/- 0.56 m3/s (sd over 3 seeds)
Seed |bias|: 8.94 +/- 2.83 m3/s

**Proposed bias guardrail tau** = max(5.0, mean + 3 sd) = **17.44 m3/s**
**Proposed time budget** = 3 x time-to-best-epoch = **900 s**
