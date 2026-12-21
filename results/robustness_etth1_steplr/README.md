# ETTh1, 10 % of the training data: rerun with a step-based learning rate

Used in the report, Section 7 ("Ridge wins when data is scarce"), Section 4 and the caption of the ETTh1 robustness figure in the appendix.

## Why

With 10 % of ETTh1 (864 rows) there are only 49 training windows for L = 720, H = 96. The official schedule
(`lradj=type3`) multiplies the learning rate by 0.9 after every pass over the training data, and with 49 windows
one pass is a single step (batch 128). The rate is below 1e-5 after 50 steps, so training stops with a training
MSE of 0.52 (see `results/robustness_etth1/logs/*frac0.1*`).

## What was changed

Nothing in `external/RootPurge` was modified. `run_forecasting_steplr.py` is a copy of the official
`linear_model/run_forecasting.py` with three small changes:

1. `_steplr()` sets the learning rate after every step from the environment variable `RP_LR_MODE`:
   * `official`: unchanged, per-pass decay
   * `step`: the official type3 rule (constant for 3 passes, then x0.9 per pass), with a pass counted as
     `RP_PASS_STEPS` = 62 steps (one pass over the full ETTh1 training set, 7825 windows / 128)
   * `constant`: a fixed learning rate of 5e-4
2. The per-pass `adjust_learning_rate` is only called in `official` mode.
3. The validation interval can be set with `RP_VAL_EVERY` (default 50, as in the official code).

`robust_run_steplr.py` is the same wrapper as `results/robustness_etth1/robust_run.py`, which keeps the most
recent fraction of the training rows. It runs the copy above and sets `np.Inf = np.inf`, which numpy 2 removed.

## Files

* `sweep.sh`: the main runs (official sanity check, step for lambda in {0, 0.125, 0.25, 0.5}, constant for lambda = 0), five seeds
* `sweep2.sh`: the step schedule with validation every 10 steps (1000 steps) to check the early-stopping resolution
* `parse.py`: reads `logs/` and picks the test MSE at the lowest validation MSE (as the official code does). It writes `rerun_all_runs.csv` and prints the table in `summary.txt`.
* `logs/`: one log per run

Run from anywhere with `PY=/path/to/python bash sweep.sh`. The official code writes checkpoints to `model_result/` in the repo root.
Runs were made on CPU in a Linux container (torch 2.16): about 3 minutes per 5000-step run.

## Results (test MSE, mean of 5 seeds, lambda chosen on validation)

| schedule | lambda = 0 | Root Purge (lambda = 0.5) | train MSE at the end |
|---|---|---|---|
| official (from results/robustness_etth1) | 0.766 | 0.726 | 0.52 |
| step | 0.687 +- 0.017 | 0.601 +- 0.014 | 0.0007 |
| step, validation every 10 steps | 0.687 | 0.600 | 0.0013 |

Constant gives the same numbers as step, because the best checkpoint (step 50) comes before any decay.
For comparison: OLS 0.700, ridge 0.423, 1D CNN 0.471 (results/task_b). The 15 % and 25 % runs also decay faster
than with full data and were not rerun.
