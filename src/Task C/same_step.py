"""Table 9: why the gain grows with the level shift on ETTh1 at H = 336 in the frequency domain.

Validation keeps the plain model (lambda = 0) from an earlier step than Root Purge (lambda = 0.5). So we train both again
with the authors' script, save the weights on the way and compare them at the same step. "Missed" is the mean squared
share of an added level shift that the forecast misses, the same as in TaskC_Diagnosis.ipynb.

Run from anywhere (10 models, about 5 minutes on an M4 Pro). It needs the data and code that run_all.sh downloads:
    ~/.virtualenvs/Introduction-to-Machine-Learning-Portfolio/bin/python "src/Task C/same_step.py"
Writes results/diagnosis/same_step.csv and prints the table.
"""
import os
import re
import runpy
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "external" / "RootPurge" / "RootPurge"
OFFICIAL = ROOT / "results" / "official"            # the models we use in the report, from task E
OUT = ROOT / "results" / "diagnosis" / "same_step.csv"
N_PARALLEL = int(os.environ.get("N_PARALLEL", 8))

L, H = 720, 336
LAMBDAS = [0.0, 0.5]
SEEDS = [2021, 2022, 2023, 2024, 2025]
STEPS = [500, 1000, 2000, 5000]


def train(lam, seed, folder):
    """Run the authors' script as in task E, but also save the model at the steps in STEPS."""
    sys.path[:0] = [str(CODE / p) for p in ("linear_model", "", "genTS", "genTS/external/tslib")]
    import torch
    import genTS.external.tslib.utils.tools as tools

    class SaveSteps(tools.EarlyStopping):
        step = 0

        def __call__(self, val_loss, model, path):      # the authors' script calls this every 50 steps
            self.step += 50
            if self.step in STEPS:
                torch.save(model.state_dict(), f"{folder}/{self.step}.pth")
            super().__call__(val_loss, model, path)

    tools.EarlyStopping = SaveSteps
    os.chdir(folder)
    Path("datasets").symlink_to(ROOT / "datasets", target_is_directory=True)
    sys.argv = f"""run_forecasting.py --task_name long_term_forecast --is_training 1 --root_path datasets/time_series/ETT-small/
        --data_path ETTh1.csv --model_id ETTh1 --model SpecLinear --data ETTh1 --features M --seq_len {L} --label_len 0
        --pred_len {H} --batch_size 128 --d_model 64 --enc_in 7 --dec_in 7 --c_out 7 --learning_rate 5e-4
        --train_steps {max(STEPS)} --regu_coef {lam} --seed {seed} --dropout 0.0""".split()
    runpy.run_path(str(CODE / "linear_model" / "run_forecasting.py"), run_name="__main__")


def weights_at_steps(lam, seed):
    """Train one model in its own process and return the weights (L, H) at every step in STEPS."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory() as folder:
        run = subprocess.run([sys.executable, __file__, "train", str(lam), str(seed), folder], env=env,
                             capture_output=True, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"lambda {lam}, seed {seed} failed:\n{run.stderr[-2000:]}")
        weights = {}
        for step in STEPS:
            file = f"{folder}/{step}.npy"
            subprocess.run([sys.executable, OFFICIAL / "extract_weight.py", f"{folder}/{step}.pth", "SpecLinear",
                            str(L), str(H), file], check=True, env=env)
            weights[step] = np.load(file)
    print(f"lambda {lam}, seed {seed} done", flush=True)
    return weights


def kept_step(name):
    """The step where the authors' script last saved the model. best_step in the json files can be earlier,
    because it uses the validation error rounded to 3 decimals."""
    step = kept = None
    for line in (OFFICIAL / "logs" / f"{name}.log").read_text().splitlines():
        if line.startswith("Step: "):
            step = int(re.match(r"Step: (\d+)", line)[1])
        elif line.startswith("Validation loss decreased"):
            kept = step
    return kept


def shift_ages(n=4000):
    """Steps since the level changed, for strongly shifted validation windows. Same as in TaskC_Diagnosis.ipynb."""
    raw = pd.read_csv(ROOT / "datasets" / "time_series" / "ETT-small" / "ETTh1.csv").iloc[:, 1:].to_numpy(float)
    n_train, n_val = 8640, 2880
    scaled = (raw - raw[:n_train].mean(0)) / raw[:n_train].std(0)
    w = np.lib.stride_tricks.sliding_window_view(scaled[n_train - L:n_train + n_val], L + H, axis=0)
    x, y = w[..., :L], w[..., L:]
    shift = np.abs((y.mean(-1) - x.mean(-1)) / x.std(-1).mean(0))
    strong = np.argwhere(shift >= np.quantile(shift, 0.8))
    sample = np.random.default_rng(0).choice(len(strong), min(n, len(strong)), replace=False)
    t = np.arange(1, L)
    ages = []
    for i, c in strong[sample]:
        total = np.cumsum(x[i, c])
        difference = (total[:-1] - t * total[-1] / L) ** 2 / (t * (L - t))  # largest at the best split
        ages.append(L - 1 - int(np.argmax(difference)))
    return np.array(ages)


def missed_share(W, ages):
    """Mean of (1 - g)² over the forecast steps, where g is the share of the shift that the forecast follows."""
    followed = np.cumsum(W[::-1].astype(float), axis=0)
    return ((1 - followed) ** 2).mean(1)[ages - 1].mean()


def main():
    ages = shift_ages()
    rows = []
    for lam in LAMBDAS:
        for seed in SEEDS:
            name = f"SpecLinear_H{H}_lam{lam}_seed{seed}"
            W = np.load(OFFICIAL / "weights" / f"{name}.npy")
            rows.append(("kept model", lam, seed, kept_step(name), missed_share(W, ages)))

    jobs = [(lam, seed) for seed in SEEDS for lam in LAMBDAS]
    with ThreadPoolExecutor(N_PARALLEL) as pool:
        for (lam, seed), weights in zip(jobs, pool.map(lambda job: weights_at_steps(*job), jobs)):
            rows += [("trained again", lam, seed, step, missed_share(W, ages)) for step, W in weights.items()]

    table = pd.DataFrame(rows, columns=["model", "lam", "seed", "step", "missed"])
    table.sort_values(["model", "lam", "seed", "step"]).round(5).to_csv(OUT, index=False)

    kept = table[table.model == "kept model"].groupby("lam").agg(
        first_step=("step", "min"), last_step=("step", "max"), missed=("missed", "mean"))
    same = table[table.model == "trained again"].pivot_table(index="lam", columns="step", values="missed")
    print(kept.join(same).round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train(*sys.argv[2:])
    else:
        main()
