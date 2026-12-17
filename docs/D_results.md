# Grade D: Weather reproduction and robustness

*Notebooks:*
* *`../src/Task D/ReproduceOnDataset2.ipynb`: RRR.*
* *`../src/Task D/ReproduceOnDataset2_RootPurge.ipynb`: Root Purge, 80 runs. Results are in `results/official_weather/`.*
* *`../src/Task D/ReproduceOnDataset2_Robustness.ipynb`: robustness tests, 270 runs. Results are in `results/robustness_weather/`.*

*Everything uses the authors' official code, run unmodified on CPU.*

## 1. Reproduction on Weather (Dataset 2)

The setup matches E. Look-back L = 720, H ∈ {96, 336}, 5 seeds (2021–2025), and the official 70/10/20 split. The data is z-scored on the training part, and there is one linear map per channel (21 channels, `--individual True`). The table gives test MSE as mean ± std over 5 seeds, with test MAE and the paper's value next to it.

| H | Method | λ / rank | Test MSE | Test MAE | Paper |
|---|---|---|---|---|---|
| 96 | OLS (closed form) | full rank | 0.1411 | 0.1908 | – |
| 96 | RRR | rank 6 (val) | **0.1403** | **0.1903** | 0.140 |
| 96 | Linear, GD λ=0 (time) | – | 0.1432 ± 0.0008 | 0.1945 | 0.143 |
| 96 | Root Purge (time) | 0.25 (val) / 0.5 (paper) | 0.1425 ± 0.0006 | 0.1947 | 0.142 |
| 96 | Linear, GD λ=0 (freq.) | – | 0.1431 ± 0.0002 | 0.1953 | 0.145 |
| 96 | Root Purge (freq.) | 0.25 | 0.1425 ± 0.0002 | 0.1954 | 0.142 |
| 336 | OLS (closed form) | full rank | 0.2336 | 0.2751 | – |
| 336 | RRR | rank 12 (val) | **0.2324** | **0.2743** | 0.232 |
| 336 | Linear, GD λ=0 (time) | – | 0.2364 ± 0.0005 | 0.2779 | 0.237 |
| 336 | Root Purge (time) | 0.5 (val) / 0.25 (paper) | 0.2365 ± 0.0002 | 0.2785 | 0.235 |
| 336 | Linear, GD λ=0 (freq.) | – | 0.2383 ± 0.0002 | 0.2801 | 0.238 |
| 336 | Root Purge (freq.) | 0.5 (val) / 0.25 (paper) | 0.2377 ± 0.0002 | 0.2798 | 0.238 |

**Findings**

1. **The published Weather numbers reproduce.** Every Root Purge and RRR value is within 0.0015 of the paper. RRR matches exactly (0.140 and 0.232). On Weather, unlike ETTh1 at H=336, the honest validation-only rank selection gives the same result as the paper's protocol.
2. **On Weather the regularisers barely matter.** Root Purge improves its own baseline by only 0.0006 MSE (0.4 %) at H=96 and by −0.0001 to 0.0006 at H=336 (time and frequency domain). That is about one seed standard deviation, and MAE does not improve at all. On ETTh1 the gain was 0.016 (4.4 %).
3. **Closed-form OLS beats every gradient-trained model on Weather**, Root Purge included, at both horizons. RRR is the best method overall. So the gradient-trained baseline that Root Purge is compared against is weak here. Weather has about 36 k training windows per channel, which is plenty to estimate a 720 × H map well. This fits the paper's own claim that the regularisers matter most on *small* datasets.
4. **Roots** (`results/official_weather/weather_roots_OT_H*.png`, channel OT). The unit root r = 1 is present in every model, as on ETTh1. The time-domain models keep every root on or inside the unit circle (max |r| = 1.000), and Root Purge at λ = 0.5 pulls a few interior roots slightly further in. The frequency-domain models have one real root outside the circle (|r| ≈ 1.08 at H=336), the same artefact as on ETTh1. The differences between λ = 0 and λ = 0.5 are small, which matches the small accuracy gain.

## 2. Robustness on Weather

All of these use the frequency-domain model (the paper's main model) at H = 96, with 5 seeds per condition. Only the training set is changed; validation and test stay clean. For Root Purge, λ is chosen on validation from {0.125, 0.25, 0.5}. "Gain" is Root Purge's relative improvement over GD at λ = 0. Tables are in `results/robustness_weather/robustness_*.csv`, and the plot is `robustness_weather.png`.

### Added Gaussian noise (σ in z-score units, added to the training series)

| σ | OLS | GD λ=0 | Root Purge | gain |
|---|---|---|---|---|
| 0 | 0.1411 | 0.1431 | 0.1425 | 0.43 % |
| 0.25 | 0.1448 | 0.1463 | 0.1456 | 0.44 % |
| 0.5 | 0.1481 | 0.1495 | 0.1490 | 0.36 % |
| 1.0 | 0.1545 | 0.1560 | 0.1558 | 0.14 % |

**The gain from Root Purge does not grow with noise; it shrinks.** The paper motivates Root Purge as a defence against spurious roots caused by noise, so we expected the opposite. One explanation is that i.i.d. noise added to the inputs acts as an implicit ridge penalty on the least-squares fit (the classic noise-injection result). The added noise therefore already regularises the plain model, which leaves less for Root Purge to do. Closed-form OLS stays best at every noise level.

### Fraction of training data (the paper's data-scaling claim)

| fraction (windows/channel) | OLS | GD λ=0 | Root Purge | gain |
|---|---|---|---|---|
| 5 % (1 029) | 0.3312 | 0.2585 | **0.2485** | 3.9 % |
| 10 % (2 874) | 0.1739 | 0.1839 | **0.1695** | **7.8 %** |
| 25 % (8 407) | **0.1471** | 0.1532 | 0.1506 | 1.7 % |
| 50 % (17 629) | **0.1429** | 0.1461 | 0.1458 | 0.2 % |
| 100 % (36 072) | **0.1411** | 0.1431 | 0.1425 | 0.4 % |

**This supports the paper's data-scaling claim.** Root Purge's gain is largest when data is scarce: 7.8 % at 10 % of the data, against 0.4 % with all of it. Its curve is also flatter. With 10 % of the data it is within 0.027 MSE of its full-data result, while GD loses 0.041. At 5 % (1 029 windows for 720 parameters per channel) closed-form OLS collapses (0.331), and both gradient-trained models do far better. Early stopping is acting as a regulariser there, and Root Purge adds to it. Once there are more than about 8 000 windows, OLS is best again.

### Look-back window length

| L | OLS | GD λ=0 | Root Purge | gain | paper RP / RRR |
|---|---|---|---|---|---|
| 96 | 0.1644 | 0.1684 | 0.1684 | −0.05 % | 0.168 / 0.164 |
| 192 | 0.1505 | 0.1542 | 0.1548 | −0.36 % | 0.155 / 0.150 |
| 336 | 0.1433 | 0.1460 | 0.1463 | −0.22 % | 0.146 / 0.143 |
| 720 | 0.1411 | 0.1431 | 0.1425 | +0.43 % | 0.142 / 0.140 |

**Root Purge only helps at the longest look-back.** For L ≤ 336 it is slightly *worse* than the plain model, although it still matches the paper's own numbers for those settings. This fits the theory. A short look-back has few parameters (L × H) and few spurious roots, so there is little noise in the null space to remove. The penalty then only adds bias. Longer windows help every model, and OLS/RRR stay best at every L.

### Regularisation strength λ

| λ | 0 | 1/32 | 1/16 | 1/8 | **1/4** | 1/2 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.1431 | 0.1429 | 0.1428 | 0.1426 | **0.1425** | 0.1425 | 0.1431 | 0.1450 | 0.1487 |
| σ = 0.5 | 0.1495 | 0.1494 | 0.1493 | 0.1491 | **0.1490** | 0.1491 | 0.1500 | 0.1524 | 0.1573 |

* **The test MSE is U-shaped in λ, with its minimum at λ = 0.25** on both clean and noisy data. Validation picks exactly this λ in both cases, so the honest and the paper selection rules agree.
* The useful range is narrow and the improvement is shallow: at most 0.0006 MSE, and λ ≥ 1 is clearly harmful. **λ hurts MAE monotonically** (0.1953 at λ = 0, 0.1961 at λ = 0.5, 0.2054 at λ = 4). Root Purge trades a few large errors for many small ones.
* This differs from ETTh1, where validation MSE was still falling at λ = 0.5 (see E). The best λ depends on the dataset, so it has to be tuned.

## Summary for the report

* **Both datasets reproduce the paper within 0.002 MSE** with the authors' code, over 5 seeds and at both horizons.
* **How much Root Purge helps depends on how scarce the data is.** It gives large gains on the small ETTh1 (about 8 k windows) and when Weather is cut to 5–10 % of its data. It gives negligible gains on full Weather (36 k windows per channel), with a short look-back, or under heavy added noise.
* **The data-scaling claim holds; the noise claim does not show up** as a larger gain under synthetic i.i.d. noise.
* **Closed-form OLS/RRR is a strong baseline** that the paper underplays. On full Weather it beats every gradient-trained model. The grade-B tests (ridge and early stopping) follow up on this.
