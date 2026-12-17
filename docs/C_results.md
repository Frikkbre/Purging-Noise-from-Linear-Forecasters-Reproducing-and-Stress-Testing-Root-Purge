# Grade C, part 1: uncertainty (prediction intervals)

*Notebook: `src/TaskC_Uncertainty.ipynb`. The numbers come from `results/uncertainty/summary_90.csv`, and the figures are in the same folder. Part 2 (diagnosing the likely failure) is in `docs/C_diagnosis.md`.*

## Setup

* **Task:** prediction intervals from validation residual quantiles, with their empirical coverage on the test period.
* **Models:** the ones from E and D. OLS and RRR (closed form), and the gradient-trained linear model (λ = 0) and Root Purge in the time and frequency domains. L = 720, H ∈ {96, 336}, on ETTh1 and Weather. Rank and λ are chosen on validation MSE only.
* **Method:** for every channel and forecast step we take the 5% and 95% quantiles of the validation residuals and add them to the test forecast. This gives a 90% interval. The test period is only used to measure coverage.
* **Measures:** *coverage* (share of test values inside the interval, target 90%), average *width* in z-scored units, and the *interval score* (width plus a penalty for every miss, lower is better).
* **Confidence intervals:** 95%, from a block bootstrap over the test period with blocks of 7 days (14 days for ETTh1 at H = 336), because neighbouring forecast windows overlap.
* **Seeds:** 5 for the gradient-trained models on both datasets. D saved Weather weights for seed 2021 only, so seeds 2022–2025 were retrained with the same script and arguments in `src/TaskC_Diagnosis.ipynb`.

## Results

90% intervals. Root Purge is the frequency-domain model, the paper's main model. All six models are in the notebook and in `summary_90.csv`.

| Dataset | H | Model | Setting | Coverage % [95% CI] | Width | Interval score | Score vs OLS % [95% CI] |
|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | OLS | full rank | 94.1 [93.2, 94.9] | 2.509 | 3.155 | – |
| ETTh1 | 96 | RRR | rank 12 | 94.1 [93.2, 95.0] | 2.493 | 3.134 | −0.67 [−1.29, −0.03] |
| ETTh1 | 96 | Root Purge | λ=0.5 | 94.3 [93.4, 95.1] | 2.515 | **3.114** | −1.30 [−2.16, −0.46] |
| ETTh1 | 336 | OLS | full rank | 94.9 [93.8, 95.9] | 3.589 | 4.210 | – |
| ETTh1 | 336 | RRR | rank 6 | 94.8 [93.8, 95.8] | 3.571 | 4.195 | −0.35 [−0.78, +0.15] |
| ETTh1 | 336 | Root Purge | λ=0.5 | 95.2 [94.3, 96.1] | 3.528 | **4.112** | −2.34 [−3.06, −1.67] |
| Weather | 96 | OLS | full rank | 94.1 [92.8, 95.5] | 1.298 | 1.539 | – |
| Weather | 96 | RRR | rank 6 | 94.2 [92.8, 95.5] | 1.293 | **1.534** | −0.27 [−0.31, −0.22] |
| Weather | 96 | Root Purge | λ=0.25 | 94.1 [92.7, 95.5] | 1.315 | 1.556 | +1.15 [+0.77, +1.56] |
| Weather | 336 | OLS | full rank | 92.6 [90.0, 94.9] | 1.695 | 2.064 | – |
| Weather | 336 | RRR | rank 12 | 92.6 [90.0, 94.9] | 1.691 | **2.058** | −0.28 [−0.31, −0.24] |
| Weather | 336 | Root Purge | λ=0.5 | 92.7 [90.1, 95.0] | 1.715 | 2.082 | +0.85 [+0.42, +1.27] |

**Findings**

1. **On average the intervals are too wide.** They cover 93–95% instead of 90%. The reason is that the validation period was harder to predict than the test period: Root Purge's test MSE is only 37–53% of its validation MSE. Weather at H = 336 is borderline, because its confidence interval reaches down to about 90%.
2. **The average hides channels that fail** (`coverage_by_channel.png`). On ETTh1, `HUFL` and `MUFL` get only about 86%, clearly below 90% for all six models and both horizons, while the other five channels are clearly above. On Weather the lowest channels get about 85% (air pressure and, at H = 336, air density), but the test period is only 73 days long and every one of those confidence intervals includes 90%. We cannot say that any single Weather channel fails.
3. **Coverage follows the shift between validation and test.** Channels whose error grew from validation to test are the ones with low coverage (rank correlation between the error ratio and coverage: −0.94 on ETTh1, −0.92 on Weather).
4. **A better point forecast gives only slightly better intervals.** Root Purge has the best interval score on ETTh1, 1.3–2.3% better than OLS. On Weather it is about 1% worse than OLS for all 5 seeds, and so is the same model without Root Purge, so the gap comes mostly from gradient descent against the closed form. This agrees with the MSE results in D. No model fixes the weak channels.
5. **Coverage changes over time** (`coverage_over_time.png`). On ETTh1 (H = 96) it falls from 96% in November to 93% in January and February. On Weather (H = 336) the 7-day average moves between 79% and 98%. Quantiles fixed once on validation cannot follow this. It is a natural starting point for the diagnosis task.

## Limitations

* **Confidence intervals cover the test period, not the seeds.** The seeds matter little, though: the coverage has a standard deviation of at most 0.08 percentage points between them. The four retrained Weather seeds are not identical to the ones in D, because another computer was used, but the averages agree.
* **λ is limited to the paper's grid (at most 0.5).** The robustness tests in D show that validation picks λ = 2 on ETTh1 at H = 96, with a test MSE of 0.351 instead of 0.359. Root Purge could probably do somewhat better there. Those weights were not saved, so we have no intervals for them.
* **No guarantee of 90%.** The method assumes that validation and test residuals behave alike, and here they lie in different seasons. Validation was also used to choose rank, λ and the best training step.
* **Fixed width.** For a given channel and step every forecast gets the same width, so the intervals cannot show that some days are harder than others. The 90% also holds per time step, not for a whole forecast path.
* **Few independent blocks.** The test periods hold about 8–17 blocks, so the confidence intervals are approximate.
* **Error values in Weather.** Three channels contain `-9999` in the training period. We kept them, as the official pipeline does. They make the scaled values of `OT` and `wv` about 21 and 31 times too small, so these two barely count in the average width and interval score. Coverage is not affected by the scaling.

## For the report

Suggested for the main text (9-page limit): the table above, `coverage_by_channel.png` and `coverage_over_time.png`. The other four figures fit in an appendix.
