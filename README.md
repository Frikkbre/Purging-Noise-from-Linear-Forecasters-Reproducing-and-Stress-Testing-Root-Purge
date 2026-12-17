# Introduction to Machine Learning Portfolio

## Frikk Brændsrød
## Simen "The deagle "Gudbransen


### Task
Characteristic Root Analysis and Regularization for Linear Time Series Forecasting (book chapters 4, 13) Idea. A linear forecaster behaves like a linear difference equation, and the characteristic roots of
what it learns govern its long-term forecasts. With noisy data, models learn spurious roots, and
suppressing them needs disproportionately more training data. The authors propose rank reduc-
tion (Reduced-Rank Regression and Direct Weight Rank Reduction) and an adaptive regulariser,
Root Purge, that learns a noise-suppressing null space. Paper · Code
Datasets. Two standard long-horizon forecasting benchmarks from the paper’s experiments, for
example Dataset 1: ETTh1 and Dataset 2: Weather (the preprocessed file is linked from the Auto-
former repository). Confirm in the paper which benchmarks it reports before week 2.

### [The paper](https://arxiv.org/abs/2509.23597)

### [The code](https://github.com/Wangzzzzzzzz/RootPurge.git)

### [Dataset 1](https://github.com/zhouhaoyi/ETDataset.git)

#### [Dataset 2](https://github.com/thuml/Autoformer.git)

### How to run

```bash
./run_all.sh
```

This installs the Python environment, downloads the two datasets and the paper's code, and runs all the notebooks. The finished notebooks are saved in `executed/`. It needs `git`, `curl` and [uv](https://docs.astral.sh/uv/), on macOS or Linux.

The saved runs in `results/` are reused. On a new computer, task C first trains 64 Weather models that are too large for git, which takes about two hours. To run only some of the tasks: `./run_all.sh E D B A`.
