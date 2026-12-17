# Task B: Ridge, early stopping and a 1D CNN vs Root Purge

Notebook: `src/Task B/Task B: Ridge, early stopping and 1D CNN.ipynb` (helpers in the same folder: `forecast_lib.py` and `b_models.py`).
Raw runs: `results/task_b/runs/` (80 JSONs: 2 datasets × 8 conditions × 5 seeds). Tables: `results/task_b/*.csv`.

## Setup
- Data, splits, look-back L = 720 and the perturbation (keep the last fraction of the training rows, then add Gaussian noise σ in z units, seeded) are the same as in D (`robust_run.py`), so every number is comparable with the authors' Root Purge runs from D.
- **OLS / Ridge:** closed form on the same instance-normalised channel-independent linear model. α is relative to the mean diagonal of XᵀX and chosen on clean validation MSE from {0, 1e-4 … 100}.
- **Linear (GD):** the same linear model trained with Adam at a constant LR (5e-4, 5000 steps, batch 256). We report the early-stopping checkpoint (best validation MSE) and the final model.
- **1D CNN:** three strided Conv1d layers with GELU, dropout and a linear head, trained with Adam and early stopping. The two datasets use different versions:
  - ETTh1: 8 → 16 → 16 channels (~71k parameters at H = 96), dropout 0.3, learning rate 3e-4, weight decay 1e-3, chosen on ETTh1 validation.
  - Weather: 16 → 32 → 32 channels (~146k parameters at H = 96), learning rate 1e-3, no weight decay. The dropout was not saved with the runs; 0.1 reproduces them best.
- **Root Purge (authors):** the official frequency-domain model from D, with λ chosen per condition on validation MSE. "Linear GD λ=0" is the same official code with λ = 0.
- All test numbers are means ± std over seeds 2021–2025. The closed-form OLS/Ridge are deterministic on clean data.

## Main table (test MSE, H = 96 unless stated)

| Dataset | Condition | OLS | Ridge | Linear, no ES | Linear, ES | 1D CNN (ES) | Root Purge |
|---|---|---|---|---|---|---|---|
| ETTh1 | clean | 0.375 | 0.373 | 0.381 | 0.381 | 0.384 | **0.359** |
| ETTh1 | σ = 0.5 | 0.369 | 0.369 | 0.377 | 0.375 | 0.384 | **0.360** |
| ETTh1 | σ = 1 | 0.370 | 0.370 | 0.377 | 0.376 | 0.388 | **0.366** |
| ETTh1 | 25 % data | 0.409 | **0.388** | 0.411 | 0.410 | 0.411 | 0.392 |
| ETTh1 | 10 % data | 0.700 | **0.423** | 0.686 | 0.537 | 0.471 | 0.726 |
| ETTh1 | clean, H = 336 | 0.439 | 0.427 | 0.446 | 0.444 | 0.444 | **0.424** |
| Weather | clean | **0.141** | **0.141** | 0.152 | 0.152 | 0.149 | 0.143 |
| Weather | σ = 1 | **0.155** | **0.155** | 0.165 | 0.165 | 0.164 | 0.156 |
| Weather | 10 % data | 0.174 | **0.166** | 0.180 | 0.179 | 0.171 | 0.170 |
| Weather | 5 % data | 0.331 | **0.232** | 0.310 | 0.261 | 0.236 | 0.249 |
| Weather | clean, H = 336 | **0.234** | **0.234** | 0.247 | 0.247 | 0.242 | 0.238 |

Seed std is below 0.006 everywhere except Root Purge at 10 % ETTh1 (0.024), and largest for the CNN. The full table with all conditions (σ = 0.25, 50 % / 25 % data), MAE and std is `results/task_b/main_table.csv`. Relative gaps to Root Purge are in `vs_rootpurge_pct.csv`.

![Noise and training-fraction sweeps](../figures/task_b/b_noise_fraction.png)

*Figure B1. Test MSE vs training noise (left) and training fraction (right, log scale) at H = 96. Error bars are ± 1 std over 5 seeds.*

## Findings
1. **Root Purge is a data-regime-dependent regulariser.** On ETTh1 with full data it beats every alternative, by about 4 % over ridge on clean data and still 1 % at σ = 1. With 10 % of the data it collapses (0.726, as bad as unregularised OLS), while ridge stays at 0.423, 42 % better. The validation-chosen λ cannot fix a model that has too few windows to estimate its roots.
2. **On Weather, plain closed-form OLS is already as good as Root Purge or better** (0.141 vs 0.143 clean, and the same ordering at every noise level). Validation chooses α = 0, so ridge equals OLS until the data is scarce. At 5 % ridge (α = 30) wins clearly: 0.232 vs 0.249.
3. **Part of Root Purge's gain is the optimiser, not the regulariser.** The authors' GD λ = 0 run is close to OLS, but our own constant-LR Adam training of the same model is 2–7 % worse. The comparison of a regulariser to a baseline is only fair when both are optimised equally well.
4. **Early stopping only matters when data is scarce.** With full data the ES checkpoint and the final linear model are equal to within 0.001. At 10 % ETTh1 early stopping cuts MSE from 0.686 to 0.537, and at 5 % Weather from 0.310 to 0.261. It still does not reach ridge. The authors' LR schedule decays to about 1e-7, so early stopping never triggers in their runs (checked in all 236 D logs: ES test MSE = final test MSE).
5. **The 1D CNN is not better than linear models with enough data,** but it degrades more gracefully than unregularised linear models (0.471 at 10 % ETTh1, 0.236 at 5 % Weather). Training noise hurts it more than the linear models on ETTh1. On ETTh1 with full data its final model is slightly better than its ES checkpoint, while with scarce data early stopping is essential (up to 0.08 MSE gain).
6. **A simple average of the linear model and the CNN beats both members in every condition** (e.g. ETTh1 clean 0.369, Weather 5 % 0.222), and on Weather 5 % it is the best model overall. This is the starting point for A.

## Failure cases: level shifts

The C failure atlas found that Root Purge fails on windows where the level of the series shifts. We ran a similar test for the B models. For every test window the level shift is |mean(target) − mean(look-back)|, averaged over channels. Instance normalisation assumes the future level equals the look-back mean, so a large shift is a change none of these models can see coming. We split the test windows into fifths by shift size and compare each model with Root Purge in the most-shifted fifth (Q5) and in the other four fifths (Q1–4). This uses clean data and the mean over five seeds. The errors per window come from task A, where the linear model and the CNN were trained with the settings above. Root Purge is the same model as in the main table. Table with all intervals: `results/task_b/level_shift.csv`, notebook section 6.

*Test MSE relative to Root Purge, in %: Q1–4 / Q5 (most shifted). Negative = better than Root Purge. \* = the 95 % interval (block bootstrap over the test period, as in C) does not include zero.*

| Dataset, H | OLS | Ridge | Linear ES | 1D CNN | Linear + CNN | Authors' λ = 0 |
|---|---|---|---|---|---|---|
| ETTh1, 96 | +5.4* / +1.1 | +4.8* / +0.8 | +6.9* / +2.2 | +6.2* / +11.6* | +2.6* / +3.0* | +5.2* / +1.4 |
| ETTh1, 336 | +3.1* / +5.8* | −1.8 / +10.0 | +4.3* / +6.6* | +3.3 / +8.2* | −0.1 / +4.1* | +1.1 / +3.9 |
| Weather, 96 | −0.1 / −3.3* | −0.1 / −3.3* | +7.6* / +4.7* | +5.3* / +3.7 | +2.0* / 0.0 | +0.9* / −0.9 |
| Weather, 336 | −0.3 / −4.5* | −0.3 / −4.5* | +5.5* / +0.6 | +3.0 / −0.7 | +0.8 / −2.3* | +0.9* / −1.0* |

7. **Level shifts are hard for every model.** On Weather the MSE is 2.2 (H = 96) and 2.6 (H = 336) times as high in the most shifted fifth as in the most stable one for ridge, and about the same for the others. On ETTh1 the increase is smaller (1.2 times for ridge).
8. **Root Purge's advantage does not hold on shifted Weather windows.** There OLS beats it by 3.3 % and 4.5 %, and is better in about 80 % of the windows, while the two are equal elsewhere. Validation chooses α = 0 on Weather, so ridge is the same model as OLS: no regularisation is best here. Root Purge is also about 1 % worse than its own λ = 0 baseline (only clear at H = 336). This fits the C finding and why Root Purge does not help on full Weather.
9. **ETTh1 is mixed.** At H = 96 Root Purge is about 5 % better than OLS and ridge on ordinary windows, but only about 1 % on the shifted fifth, which is within the uncertainty. At H = 336 it is the opposite: Root Purge's advantage over OLS is larger on the shifted fifth (5.8 % against 3.1 %). It also beats ridge there (10 %), but that difference is uncertain. C found the same exception at H = 336.
10. **The CNN is clearly worse under level shifts on ETTh1, but not on Weather.** On ETTh1 it is 8–12 % worse than Root Purge on shifted windows, and better in only 10–16 % of them. On Weather it is not clearly different from Root Purge on shifted windows (+3.7 % and −0.7 %).
11. **Conclusion for the failure atlas:** neither ridge, early stopping, the CNN nor Root Purge solves level shifts. A likely reason, not tested here, is the instance normalisation, which fixes the level of the forecast to the look-back mean. Testing another normalisation is outside this portfolio.

## Caveats
- Ridge on Weather 5 % and 10 % was refit with a wider α grid after the first grid hit its upper edge. The chosen α (30 and 3) is now in the interior; see `ridge_note` in those JSONs.
- The two CNN versions were not compared in B. Task A shows that each has the lower validation MSE on its own dataset (H = 96 and 336).
- The most shifted fifth is only two to three weeks of forecast start times, so there are few independent level shifts and several intervals are wide.
- The level shift is averaged over channels. C measures it per channel, relative to the spread of that channel, so the two analyses do not pick exactly the same windows.
- Root Purge numbers come from the D runs (same seeds, splits and perturbations), not from new runs.
