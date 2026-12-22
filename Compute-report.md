# Compute report

The run_all.sh script runs all the tasks in order. 

When run on a MacBook Air M3 16gb ram, it took 8 hours and 45 minutes.\
Under the run it lost wall power for about 10 minutes which slowed it down a bit.
Realistic time would then be a bit under. 

run_all.sh reuses the saved runs in results/, so most of the training below is not done again.
The exception is the 64 Weather models in task C, which are too large for git.
The low-data reruns of Root Purge are not in run_all.sh. They are started with `python results/lowdata_steplr/sweep.py`, which skips the runs that are already saved.

## Hardware

| Machine | Used for |
|---|---|
| Desktop, NVIDIA RTX 4060 8gb VRAM, CUDA 12.1, PyTorch 2.2.2 | Task E, Root Purge in task D, robustness runs, task B on Weather |
| MacBook Pro M4 Pro, 24gb ram | Task A |
| MacBook Air M3, 16gb ram | Task C, RRR in task D, and the full run_all.sh run above |

## Training time

How long it takes to train everything again from scratch.
Every training run saves how long it took in its json file in results/.
Some runs were trained 3 or 4 at once on the same GPU, so the wall-clock time is shorter than the run times added up.

| Task | What gets trained | Machine | Runs at once | Run times added up | Wall-clock |
|---|---|---|---|---|---|
| E | 80 ETTh1 models (`results/official`) | RTX 4060 | 4 | 2.5 h | ~40 min |
| D: RRR | run_RRR.py | M3 Air | 1 | | 19 min |
| D: Root Purge | 80 Weather models (`results/official_weather`) | RTX 4060 | 3 | 8.3 h | 3 h |
| D: Robustness, ETTh1 | 250 models (`results/robustness_etth1`) | RTX 4060 | 4 | 5.3 h | ~1 h 20 min |
| D: Robustness, Weather | 250 models (`results/robustness_weather`) | RTX 4060 | 3 | 23.8 h | 7 h 56 min |
| B | 80 runs, ETTh1 on Mac CPU and Weather on RTX 4060 (`results/task_b`) | Mac CPU, RTX 4060 | 1 | 1.4 h | ~1 h 20 min |
| B: Root Purge with less data | 295 models, two learning-rate schedules and λ up to 32 (`results/lowdata_steplr`) | M4 Pro CPU | 10 | 63.6 h | 6 h 40 min |
| A | linear models and CNNs | M4 Pro | | | ~2 h |
| C | 64 Weather models (not saved in git) | M3 Air | | | 8 h 18 min |
| **Total** | | | | | **about 32 h** |

The RTX 4060 was in use for about 14 hours, most of it the robustness runs on Weather.
The Macs ran for about 18 hours, most of it task C on the M3 Air and the low-data reruns on the M4 Pro. On the M4 Pro task C takes about 2 hours.

All runs use the seeds 2021, 2022, 2023, 2024 and 2025.
