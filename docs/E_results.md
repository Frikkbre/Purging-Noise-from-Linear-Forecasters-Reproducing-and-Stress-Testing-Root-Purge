# Grade E: ETTh1 reproduction (plain linear vs RRR vs Root Purge)

*Notebook: `src/Task E/Task E: Reproduce on dataset 1.ipynb`. Numbers come from `results/official/` (`summary.csv`, `rootpurge_all_runs.csv`) and the figures are in the same folder. All numbers below are from the GPU run of the authors' code unless marked otherwise.*

## Setup

* **Code:** the authors' own scripts from `external/RootPurge` (commit `63973fc`), run in their pinned environment (Python 3.10, torch 2.2.2, numpy 1.26.0, pandas 1.5.3).
  * **Plain linear (OLS) and RRR:** `Rank_Reduction/run_RRR.py`. The only changes are that the dataset and horizon lists are cut to ETTh1 with H ∈ {96, 336}, and that the OLS weights are saved for the root plots.
  * **Root Purge:** `RootPurge/linear_model/run_forecasting.py`, with the exact arguments of `run_rootpurge_linear_logC.sh` (time domain) and `run_rootpurge_speclin_logC.sh` (frequency domain).
* **Data:** ETTh1 (7 channels, hourly). Chronological 12/4/4-month split (train/val/test). Z-score scaling is fitted on train only. Metrics are computed on the scaled data and averaged over all channels and horizon steps.
* **Model:** a channel-independent linear map from the last L = 720 steps to the next H ∈ {96, 336} steps, with instance normalisation.
* **Methods:**
  * **Plain linear:** closed-form least squares (OLS). We also report the same model trained by gradient descent with λ = 0 (Adam, lr 5e-4, batch 128, 5,000 steps). This is the baseline Root Purge is measured against in the paper.
  * **RRR:** OLS projected onto the top-ρ right singular vectors of the fitted training outputs, sweeping ρ = 6, 12, …
  * **Root Purge:** gradient training with the root-purging penalty, λ ∈ {0.125, 0.25, 0.5}. The *time-domain* model has a linear layer acting on the time series. The *frequency-domain* model has a linear layer acting on its Fourier coefficients. The paper's headline Table 1 numbers use the frequency-domain model.
* **Seeds:** 2021–2025 for every gradient-trained model (mean ± std over 5 seeds). OLS and RRR are deterministic.
* **Model selection.** For each gradient run we keep the checkpoint with the lowest validation MSE (checked every 50 steps). We report two rules for choosing the RRR rank and the Root Purge λ:
  * **Validation only:** pick the setting with the lowest validation MSE.
  * **Paper's rule (Table 1):** for RRR, take the best *test* MSE among the 3 ranks with the lowest validation MSE. For Root Purge, take the best test MSE over λ.

## Results

Test MSE and MAE on ETTh1 (L = 720). Root Purge rows are mean ± std over 5 seeds.

| H | Method | Setting | Test MSE | Test MAE | Paper MSE |
|---|---|---|---|---|---|
| 96 | Plain linear (OLS) | full rank | 0.3747 | 0.3976 | – |
| 96 | Plain linear (GD, λ=0), time domain | – | 0.3796 ± 0.0016 | 0.4031 ± 0.0018 | 0.378 |
| 96 | RRR | rank 12 (both rules) | 0.3667 | 0.3946 | 0.367 |
| 96 | Root Purge, time domain | λ=0.5 (both rules) | 0.3626 ± 0.0019 | 0.3935 ± 0.0020 | 0.362 |
| 96 | Root Purge, frequency domain | λ=0.5 (both rules) | **0.3588 ± 0.0001** | **0.3900 ± 0.0000** | 0.359 |
| 336 | Plain linear (OLS) | full rank | 0.4394 | 0.4367 | – |
| 336 | Plain linear (GD, λ=0), time domain | – | 0.4429 ± 0.0010 | 0.4413 ± 0.0016 | 0.443 |
| 336 | RRR | rank 6 (validation only) | 0.4409 | 0.4423 | – |
| 336 | RRR | rank 12 (paper's rule) | 0.4302 | 0.4321 | 0.430 |
| 336 | Root Purge, time domain | λ=0.5 (both rules) | 0.4319 ± 0.0011 | 0.4344 ± 0.0015 | 0.432 |
| 336 | Root Purge, frequency domain | λ=0.5 (both rules) | **0.4236 ± 0.0003** | **0.4289 ± 0.0001** | 0.423 |

*The paper reports MSE only, so there is no MAE to compare against. The authors' RRR script records only MSE, so the OLS and RRR MAE values come from our own reimplementation of the same solver, whose MSE matches the official script exactly (difference < 1e-15).*

Full λ sweep (test MSE, mean ± std over 5 seeds, paper value in brackets; `results/official/official_lambda.png`):

| | λ=0 | λ=0.125 | λ=0.25 | λ=0.5 |
|---|---|---|---|---|
| Time domain, H=96 | 0.3796 ± 0.0016 (0.378) | 0.3730 ± 0.0018 (0.373) | 0.3685 ± 0.0019 (0.367) | 0.3626 ± 0.0019 (0.362) |
| Time domain, H=336 | 0.4429 ± 0.0010 (0.443) | 0.4377 ± 0.0008 (0.438) | 0.4351 ± 0.0010 (0.435) | 0.4319 ± 0.0011 (0.432) |
| Frequency domain, H=96 | 0.3745 ± 0.0001 (0.374) | 0.3681 ± 0.0001 (0.368) | 0.3639 ± 0.0001 (0.364) | 0.3588 ± 0.0001 (0.359) |
| Frequency domain, H=336 | 0.4310 ± 0.0005 (0.431) | 0.4270 ± 0.0002 (0.427) | 0.4249 ± 0.0002 (0.425) | 0.4236 ± 0.0003 (0.423) |

**Headline:** the paper's ranking reproduces on ETTh1 at both horizons. Root Purge beats its own λ = 0 baseline at every horizon and in both domains: by 0.017 / 0.011 MSE (time domain, H = 96 / 336) and 0.016 / 0.007 (frequency domain). That is about 10 seed standard deviations for the time-domain model and 25–150 for the nearly deterministic frequency-domain model. Frequency-domain Root Purge is the best model overall and reproduces the paper's Table 1 values (0.359 and 0.423) to the third decimal. Against closed-form OLS, which is a stronger baseline than GD with λ = 0, the gain is smaller but still clear (0.012 / 0.008 for time domain, 0.016 / 0.016 for frequency domain). RRR improves on OLS at H = 96 under either selection rule. At H = 336 it only does so when the rank is chosen with help from the test set.

## Gaps to the published numbers, and why

1. **RRR at H = 336 depends on the selection rule.** The validation curve is lowest at rank 6, but the test curve is lowest at rank 12 (`results/official/official_rrr_sweep.png`). With the paper's rule (best test MSE among the top-3 validation ranks) we get 0.4302, matching the published 0.430. Choosing on validation only gives 0.4409, which is *worse* than plain OLS (0.4394). The published RRR result at H = 336 therefore relies on looking at the test set. ETTh1's validation period behaves differently from its test period (validation MSE ≈ 0.67–1.22 against test ≈ 0.36–0.44), so a rank chosen on validation transfers poorly.
2. **Root Purge λ sits at the edge of the grid.** Validation MSE falls monotonically with λ in every setting, so both rules pick λ = 0.5, the largest value tried. Validation MSE was still falling at λ = 0.5, which suggests larger λ could help further.
3. **Small residual gaps (≤ 0.0016).** Every one of the 16 Root Purge settings is within 0.0016 of the paper. The largest gaps are in the time-domain model at H = 96 (+0.0016 at λ = 0, +0.0015 at λ = 0.25), which is also the most seed- and device-sensitive setting (see *Compute*). The frequency-domain model is almost deterministic across seeds (std ≤ 0.0005) and lands within 0.0006 of the paper everywhere.
4. **OLS beats GD with λ = 0** (0.3747 vs 0.3796 at H = 96, 0.4394 vs 0.4429 at H = 336). Early stopping keeps the time-domain checkpoint after only about 550–1,700 steps (median 1,100), before convergence. Our interpretation is that weight components in directions the data barely excites keep their random initial values. They show up as the raised tail of the singular value spectrum (`results/official/official_singular_values_H*.png`). Root Purge shrinks exactly this tail, so part of its gain over λ = 0 is cleaning up what GD leaves behind. Its gain over OLS is the fairer measure.

## Characteristic roots

For each model we form the effective map W_eff (instance normalisation included). Each column j defines the polynomial P_j(r) = r^{L+j−1} − Σ_i W_ij r^{L−i} (paper Prop. 16). We plot the 720 roots of the one-step column j = 1 for OLS, RRR (validation-selected rank), and time- and frequency-domain Root Purge (λ = 0.5, seed 2021):

* `results/official/official_roots_H96.png`, `official_roots_H336.png`: the roots in the complex plane.
* `results/official/official_roots_frequency_H96.png`, `official_roots_frequency_H336.png`: |r| against the root's frequency in cycles per day, with daily harmonics marked.

| H | Model | Roots outside unit circle | max \|r\| | median \|r\| |
|---|---|---|---|---|
| 96 | OLS | 0 | 1.0000 | 0.9960 |
| 96 | RRR (rank 12) | 12 | 1.0017 | 0.9954 |
| 96 | Root Purge, time | 0 | 1.0000 | 0.9962 |
| 96 | Root Purge, frequency | 4 | 1.0108 | 0.9961 |
| 336 | OLS | 0 | 1.0000 | 0.9961 |
| 336 | RRR (rank 6) | 7 | 1.0020 | 0.9952 |
| 336 | Root Purge, time | 0 | 1.0000 | 0.9966 |
| 336 | Root Purge, frequency | 4 | 1.0745 | 0.9966 |

* **Every model has a root exactly at r = 1.** This is what the paper's Remark 1 predicts: with instance normalisation, each column of W_eff sums to one. It also serves as a check that the root code is correct.
* **OLS keeps a near-unit root (|r| ≥ 0.998) at almost every daily harmonic** (1, 2, …, 11 cycles per day). It extrapolates the full daily pattern with almost no damping, including high harmonics where ETTh1 is mostly noise. It also has a scattered set of roots pulled well inside the circle (|r| 0.97–0.99).
* **RRR keeps only the slow modes.** At rank 6 (H = 336) only roots at 0–3 cycles per day stay at |r| ≈ 1. Every higher harmonic is pulled in to a flat band at |r| ≈ 0.996. The truncation also pushes 7–12 low-frequency roots slightly *outside* the unit circle (max |r| ≈ 1.002). Iterated as a one-step recurrence, these would grow slowly.
* **Time-domain Root Purge sits between the two.** No root lies outside the unit circle. The low daily harmonics stay near |r| = 1, while the high ones are damped more than in OLS (at H = 336, 8–10 cycles per day: |r| 0.998–0.999 against 0.999 for OLS). This is the softer, data-driven rank reduction the paper describes.
* **Frequency-domain Root Purge** has the smoothest root pattern: |r| decreases gradually with frequency, with small peaks at the daily harmonics. It has 4 roots outside the unit circle, led by one real root at |r| = 1.011 (H = 96) and 1.075 (H = 336). The model forecasts every horizon step directly, so this does not hurt accuracy, but it would grow if the one-step map were iterated as a recurrence.

**Caveat:** with L = 720 the polynomial has degree 720, and most roots of any polynomial of that degree lie close to the unit circle. The useful information is in the *differences* between models at specific frequencies, not in the overall ring shape. Real data has no ground-truth root set, so the paper's root-distance metric (Table 2) can only be computed on synthetic data.

## Our reimplementation

We also reimplemented the time-domain models from scratch (`results/raw/`, `figures/`). It agrees with the official code within 0.0006 MSE for gradient-trained models, and exactly for OLS and RRR. Its λ = 0 and λ = 0.5 numbers are 0.3792 / 0.3632 at H = 96 and 0.4431 / 0.4324 at H = 336.

## Compute

* **Machine:** 6-core CPU, NVIDIA RTX 4060 (8 GB), torch 2.2.2+cu121.
* **OLS and RRR:** CPU only, 62 s.
* **Root Purge:** 80 runs (2 models × 2 horizons × 4 λ × 5 seeds), 4 in parallel on one GPU. 114 s per run on average, 38 minutes in total, about 0.6 GPU-hours.
* **CPU vs GPU.** The same 80 runs were first done on CPU only (321 s per run on average, about 107 minutes), so the GPU was 2.8× faster. The speed-up is limited because the model is tiny and the CPU-side data loading is the bottleneck. Results differ slightly between the two devices: per-run test MSE differs by 0.001 on average (at most 0.0085), and the mean over seeds by at most 0.002. Only the time-domain H = 96 setting shifts consistently (+0.001, about 1.5–2 seed standard deviations). The selected λ is the same for every model and horizon, and no conclusion changes. The CPU results are kept in `results/cpu_snapshot/`, and the comparison is in `results/official/cpu_vs_gpu.csv`.
