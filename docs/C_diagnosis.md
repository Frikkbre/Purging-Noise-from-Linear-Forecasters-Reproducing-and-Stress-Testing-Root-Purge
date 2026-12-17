# Grade C, part 2: diagnosing the likely failure

*Notebook: `src/TaskC_Diagnosis.ipynb`. Figures and tables are in `results/diagnosis/`. Part 1 (uncertainty) is in `docs/C_results.md`.*

**Question from the brief:** do Root Purge's gains shrink at short horizons, or on non-stationary stretches where the learned roots no longer describe the test period?

**Short answer:** non-stationary stretches. When the level of the series shifts, Root Purge loses part of its gain, and on Weather it makes the forecast worse. The learned roots do not describe changes slower than the look-back, and Root Purge makes this worse. Short horizons are not the main problem.

## Setup

* **Gain** = how much Root Purge lowers the test MSE compared with the same gradient-trained linear model without it (λ = 0). λ is chosen on validation.
* **Models:** frequency and time domain, H = 96 and 336, 5 seeds on both datasets. The weights come from E and D. D saved Weather weights for seed 2021 only, so we retrained seeds 2022–2025 with the same script and arguments.
* **Short horizons:** 120 extra runs with the official script for H = 24, 48 and 192 (frequency domain, both datasets, 5 seeds).
* **Confidence intervals:** 95%, from the same 7-day block bootstrap as in part 1.

## 1. Short horizons

* **By forecast step:** the gain is largest for the *first* steps. Over steps 1–24 it is 4.5% and 8.2% on ETTh1 (H = 96 and 336) and 1.3% and 2.6% on Weather. Over steps 193–336 nothing is left.
* **By trained horizon** (`gain_by_horizon.png`):

| Dataset | λ | H = 24 | H = 48 | H = 96 | H = 192 | H = 336 |
|---|---|---|---|---|---|---|
| ETTh1 | 0.125 | 1.6% | 1.7% | 1.7% | 1.5% | 0.9% |
| ETTh1 | 0.25 | **2.5%** | 2.7% | 2.8% | 2.6% | 1.4% |
| ETTh1 | 0.5 | 3.4% | **3.8%** | **4.2%** | **3.8%** | **1.7%** |
| Weather | 0.125 | 0.7% | 0.5% | 0.3% | 0.3% | 0.2% |
| Weather | 0.25 | **1.1%** | **0.7%** | **0.4%** | 0.4% | 0.2% |
| Weather | 0.5 | 1.4% | 0.8% | 0.4% | **0.4%** | **0.2%** |

*Bold = the λ chosen on validation.* On Weather the gain is largest at the shortest horizon. On ETTh1 a model trained for H = 24 gains less than one for H = 96, but mostly because validation picks a smaller λ. At a fixed λ the gain is nearly flat up to H = 192. On both datasets it is smallest at H = 336.

## 2. Level shifts

We split the test windows by the size of the level shift between look-back and target, and compare the 20% with the largest shift with the rest (frequency domain, gain in MSE × 10⁻³, `gain_by_level_shift.png`):

| Dataset | H | All windows | 80% with smaller shift | 20% with largest shift |
|---|---|---|---|---|
| ETTh1 | 96 | +15.7 [+8.4, +24.3] | +18.0 [+10.0, +27.4] | +6.7 [+0.2, +14.8] |
| ETTh1 | 336 | +7.4 [−3.9, +18.8] | +8.1 [−5.2, +22.0] | +4.5 [−0.5, +10.1] |
| Weather | 96 | +0.6 [−0.4, +1.5] | +1.6 [+0.7, +2.6] | **−3.3 [−5.3, −1.4]** |
| Weather | 336 | +0.5 [−0.6, +1.7] | +2.6 [+1.7, +3.6] | **−7.8 [−12.6, −3.3]** |

On Weather, Root Purge helps in calm windows and hurts in shifting ones, for all 5 seeds, and **both effects grow with λ**. They nearly cancel, which explains why the average gain on Weather looked like zero in task D.

## 3. Do the learned roots still describe the test period?

**The roots of the data have not clearly changed.** We fitted the same simple model (next hour from the last 49 hours) to the test period and to training stretches of the same length. The level root of the test period lies inside the range seen in training for 7 of 7 ETTh1 channels and 17 of 18 Weather channels, and the daily cycle is still 24 hours.

**The learned roots miss slow changes.** A cycle is continued without error only if it is a root of the learned model, so the remaining error shows which cycles the roots miss. We split the test series by cycle length, and the gain in the same way. The table shows the 20% of windows with the largest shift (frequency domain, MSE × 10⁻³, `gain_by_cycle_length.png`):

| Dataset | H | Longer than the look-back | Look-back to 1 day | About 1 day | Shorter than 1 day |
|---|---|---|---|---|---|
| ETTh1 | 96 | **−2.3 [−3.2, −1.4]** | +8.2 [+4.5, +12.9] | −0.6 [−1.9, +0.8] | +1.4 [−0.8, +4.1] |
| ETTh1 | 336 | +2.1 [+0.9, +3.1] | +1.6 [−1.3, +5.1] | −1.4 [−3.7, +0.7] | +2.2 [+1.0, +3.4] |
| Weather | 96 | **−3.6 [−4.4, −2.6]** | +0.1 [−0.6, +0.7] | **−1.1 [−2.2, −0.3]** | +1.2 [+0.5, +2.0] |
| Weather | 336 | **−7.4 [−10.5, −4.2]** | −0.1 [−2.6, +2.0] | −0.6 [−1.6, +0.2] | +0.4 [−0.2, +1.1] |

* On Weather, the cycles longer than the look-back explain nearly the whole loss. A level shift is exactly such a slow change.
* Root Purge is worse on slow cycles in 7 of 8 settings (2 datasets × 2 horizons × 2 domains). The exception is the frequency-domain model on ETTh1 at H = 336.
* On ETTh1 at H = 96 the slow cycles are only a small part. The gain is smaller in the shifted windows mainly because Root Purge gains less on daily and faster cycles there.

## 4. Controlled experiment

**Design.** Windows with a large shift may differ in other ways, so we create the shift ourselves. We take every test window, add a level step of size δ (in look-back standard deviations) to the end of the look-back and to the target, and change nothing else: same weights, same noise, same season. The age of the step is drawn from the shifts found in the *validation* period. The models are linear, so the effect can be calculated exactly, and a check with really injected steps gives the same MSE.

**Result** (`controlled_shift.png`, frequency domain, gain in MSE × 10⁻³):

| Dataset | H | δ = 0 | δ = 1 | δ = 2 | δ = 3 |
|---|---|---|---|---|---|
| ETTh1 | 96 | +15.7 | +12.9 | +4.6 | −9.2 |
| ETTh1 | 336 | +7.4 | +15.5 | +39.7 | +80.1 |
| Weather | 96 | +0.6 | −0.1 | −2.1 | −5.5 |
| Weather | 336 | +0.5 | −0.2 | −2.3 | −5.8 |

* The gain falls in **7 of 8 settings**, and faster for larger λ. This supports level shifts as a *cause*.
* On Weather the gain reaches zero at about δ = 1. The average shift in the real top-20% windows is about 2.
* **The exception** is the same setting as in section 3 (frequency domain, ETTh1, H = 336), where Root Purge handles shifts better than the plain model.
* **A clean step is milder than a real shift:** −2.1 against −3.3, and −2.3 against −7.8 on Weather. Section 3 suggests why: in real windows the level keeps moving.

**Why.** Every model has the root r = 1, which continues a constant level correctly, but only when the whole look-back is at that level. After a shift, the weights decide how fast the forecast follows. Root Purge makes the weights 4–18% smaller, and for shifts of typical age the forecast follows the new level less well. Our interpretation is that with much data (Weather) this removes something useful the model had learned, while with little data (ETTh1) it mostly removes noise.

**Extra check.** Making every cycle 5–10% longer or shorter raises the error of both models, but there is no consistent effect on the gain. A changed period is not a specific weakness of Root Purge.

## 5. Failure atlas

`results/diagnosis/failure_atlas.csv` lists 38 settings with the MSE of both models, the gain with its confidence interval, and a verdict: 20 helps, 11 unclear, 7 hurts. Six of the seven are on Weather: the 20% of windows with the largest shift, the added shift at δ = 2, and the cycles longer than the look-back, at both horizons. The seventh is the slow cycles on ETTh1 at H = 96. These are the settings to test Ridge, early stopping and the CNN on in task B.

## Limitations

* The groups in section 2 use the target period, so they explain errors afterwards and cannot be used to switch Root Purge off in advance. They also favour the pattern we found, which is why the controlled experiment is needed. Grouped by the shift already visible in the look-back, the direction on Weather is the same, but only one of four confidence intervals excludes zero.
* The comparison of roots is rough: the training period is only 3–3.5 times as long as the test period, so a small change of the roots would not be noticed.
* The retrained Weather seeds are not identical to the ones in D, because another computer was used. Single runs differ by up to 0.0011 in MSE, the averages over the seeds by at most 0.0007 (time domain) and 0.00001 (frequency domain).
* The short-horizon runs have 5 seeds but no confidence interval over the test period.
* λ is limited to the paper's grid (at most 0.5).
* The test periods hold about 8–17 independent blocks, and many settings are compared without correction, so the overall pattern is more reliable than any single interval.

## For the report

Suggested for the main text: `controlled_shift.png` and the table in section 2. The other three figures fit in an appendix.
