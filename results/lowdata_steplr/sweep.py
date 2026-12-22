"""Section 7, low-data settings: Root Purge in the frequency domain (H = 96, L = 720) with lambda up to 4 (larger if
validation still improves at the largest one) and two learning-rate schedules. "official" decays the rate after every
pass over the reduced training data, so with little data it stops training after a few hundred steps. "step" counts
the passes in full-data steps, as in results/robustness_etth1_steplr. The schedule and lambda are then both chosen on
validation, like ridge's alpha. The official-schedule runs with lambda <= 0.5 are the robustness runs in
results/robustness_*/ (GPU); all runs here are on the CPU (CPU and GPU differ by at most 0.002 MSE).

Run from anywhere (finished runs are skipped):
    ~/.virtualenvs/Introduction-to-Machine-Learning-Portfolio/bin/python results/lowdata_steplr/sweep.py
Writes runs/*.json (one per run), logs/*.log, all_runs.csv and summary.csv, and prints the table.
"""
import csv, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RP_DIR = ROOT / "external" / "RootPurge" / "RootPurge"
OUT = Path(os.environ.get("RP_OUT", HERE))
RUNS, LOGS = OUT / "runs", OUT / "logs"
WORK = Path(os.environ.get("RP_WORK", OUT / "work"))       # checkpoints of the official code, deleted after each run
STEPS = int(os.environ.get("RP_STEPS", 5000))
N_PARALLEL = int(os.environ.get("N_PARALLEL", 8))
ONLY = os.environ.get("RP_ONLY")                            # e.g. "weather:0.1:step:1:2021" for a quick test

SEEDS = [2021, 2022, 2023, 2024, 2025]
PLAN = {   # (dataset, schedule): (fractions, lambdas). ETTh1 at 10% with the official schedule stops after ~50 steps.
    ("weather", "step"): ([0.05, 0.1, 0.25], [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]),
    ("ETTh1", "step"): ([0.1, 0.25, 0.5], [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]),
    ("weather", "official"): ([0.05, 0.1, 0.25], [1.0, 2.0, 4.0]),
    ("ETTh1", "official"): ([0.25, 0.5], [1.0, 2.0, 4.0]),
}
PASS_STEPS = {"ETTh1": 62, "weather": 282}                  # one pass over the full training set: ceil(7825/128), ceil(36072/128)
DATA_ARGS = {
    "ETTh1": ["--root_path", "datasets/time_series/ETT-small/", "--data_path", "ETTh1.csv", "--data", "ETTh1",
              "--enc_in", "7", "--dec_in", "7", "--c_out", "7"],
    "weather": ["--root_path", "datasets/time_series/weather/", "--data_path", "weather.csv", "--data", "custom",
                "--enc_in", "21", "--dec_in", "21", "--c_out", "21", "--individual", "True"],
}
STEP_RE = re.compile(r"^Step: (\d+)")
VAL_RE = re.compile(r"Validation loss decreased \([^)]*--> ([\d.]+)\)")
INFO_RE = re.compile(r"train rows (\d+) -> (\d+), train windows (\d+)")


def run_name(ds, frac, mode, lam, seed):
    return f"{ds}_SpecLinear_H96_L720_frac{frac:g}_{mode}_lam{lam:g}_seed{seed}"


def run_one(ds, frac, mode, lam, seed):
    name = run_name(ds, frac, mode, lam, seed)
    res_file = RUNS / f"{name}.json"
    if res_file.exists():
        return json.loads(res_file.read_text())
    wd = WORK / name
    shutil.rmtree(wd, ignore_errors=True)
    wd.mkdir(parents=True)
    (wd / "datasets").symlink_to(ROOT / "datasets", target_is_directory=True)
    cmd = [sys.executable, "-u", str(HERE / "robust_run_steplr.py"), "--task_name", "long_term_forecast",
           "--is_training", "1", "--model_id", f"{ds}_{frac:g}_{mode}_{lam:g}_{seed}", "--model", "SpecLinear",
           "--features", "M", "--seq_len", "720", "--label_len", "0", "--pred_len", "96", "--batch_size", "128",
           "--d_model", "64", "--learning_rate", "5e-4", "--train_steps", str(STEPS), "--regu_coef", str(lam),
           "--seed", str(seed), "--dropout", "0.0"] + DATA_ARGS[ds]
    env = dict(os.environ, RP_DIR=str(RP_DIR), RP_TRAIN_FRAC=str(frac), RP_LR_MODE=mode,
               RP_PASS_STEPS=str(PASS_STEPS[ds]), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=wd, env=env, capture_output=True, text=True)
    (LOGS / f"{name}.log").write_text(p.stdout + p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed, see {LOGS / (name + '.log')}")
    forecast = next((wd / "model_result").glob("*/results/forecast.txt")).read_text()
    mse, mae = map(float, re.findall(r"mse:([\d.]+), mae:([\d.]+)", forecast)[-1])
    step = best_step = None
    for line in p.stdout.splitlines():                     # the checkpoint is saved after the step line it follows
        m = STEP_RE.match(line)
        if m:
            step = int(m.group(1))
        elif line.startswith("Validation loss decreased"):
            best_step = step
    vals = VAL_RE.findall(p.stdout)
    info = INFO_RE.search(p.stdout)
    res = dict(dataset=ds, model="SpecLinear", H=96, L=720, frac=frac, lam=lam, seed=seed, lr_mode=mode,
               pass_steps=PASS_STEPS[ds], test_mse=mse, test_mae=mae, val_mse=float(vals[-1]),
               best_step=best_step, train_steps=STEPS, train_windows=int(info.group(3)) if info else None,
               device="cpu", seconds=round(time.time() - t0, 1))
    res_file.write_text(json.dumps(res, indent=1))
    shutil.rmtree(wd, ignore_errors=True)
    return res


def run_all(jobs):
    jobs = [j for j in jobs if not (RUNS / f"{run_name(*j)}.json").exists()]
    if not jobs:
        return
    print(f"{len(jobs)} runs, {N_PARALLEL} at once", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(N_PARALLEL) as ex:
        futures = {ex.submit(run_one, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                r = f.result()
                print(f"[{i}/{len(jobs)}] {run_name(*futures[f])}: val {r['val_mse']:.4f} test {r['test_mse']:.4f} "
                      f"step {r['best_step']} ({r['seconds']:.0f}s, {(time.time() - t0) / 60:.0f} min in)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(jobs)}] FAILED: {e}", flush=True)


def load():
    """Runs from this folder, plus the official-schedule robustness runs (lambda <= 0.5) for the same settings."""
    runs = [json.loads(f.read_text()) for f in sorted(RUNS.glob("*.json"))]
    for ds in ("ETTh1", "weather"):
        with open(ROOT / "results" / f"robustness_{ds.lower()}" / "robustness_all_runs.csv") as f:
            for r in csv.DictReader(f):
                frac = float(r["frac"])
                if (int(r["L"]) == 720 and float(r["sigma"]) == 0 and frac < 1
                        and frac in PLAN[(ds, "step")][0] and int(r["H"]) == 96):
                    runs.append(dict(dataset=ds, frac=frac, lam=float(r["lam"]), seed=int(r["seed"]),
                                     lr_mode="official", test_mse=float(r["test_mse"]), test_mae=float(r["test_mae"]),
                                     val_mse=float(r["val_mse"]), device=r["device"], source="robustness run"))
    return runs


def by_lam(runs, ds, frac, mode, key="val_mse"):
    out = {}
    for r in runs:
        if r["dataset"] == ds and r["frac"] == frac and r["lr_mode"] == mode:
            out.setdefault(r["lam"], []).append(r[key])
    return {lam: v for lam, v in out.items() if len(v) == len(SEEDS)}


def main():
    for d in (RUNS, LOGS, WORK):
        d.mkdir(parents=True, exist_ok=True)
    if ONLY:
        ds, frac, mode, lam, seed = ONLY.split(":")
        run_all([(ds, float(frac), mode, float(lam), int(seed))])
        return
    lams = {(ds, frac, mode): list(ls) for (ds, mode), (fracs, ls) in PLAN.items() for frac in fracs}
    while True:                                            # in PLAN order: weather first, its runs take the longest
        run_all([(ds, frac, mode, lam, seed) for (ds, frac, mode), ls in lams.items() for lam in ls for seed in SEEDS])
        runs, grown = load(), False
        for (ds, frac, mode), ls in lams.items():          # validation still improving at the largest lambda: go on
            v = {lam: mean(x) for lam, x in by_lam(runs, ds, frac, mode).items() if lam > 0}
            if v and max(ls) < 32 and max(v) == max(ls) and min(v, key=v.get) == max(ls):
                ls.append(max(ls) * 2)
                grown = True
        if not grown:
            break
    runs = load()
    own = [r for r in runs if "source" not in r]
    with open(OUT / "all_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(own[0]))
        w.writeheader()
        w.writerows(own)
    rows = []
    for ds, fracs in ((ds, PLAN[(ds, "step")][0]) for ds in ("ETTh1", "weather")):
        for frac in fracs:
            cand = {}                                      # (schedule, lambda > 0) -> mean validation MSE
            for mode in ("official", "step"):
                for lam, v in by_lam(runs, ds, frac, mode).items():
                    if lam > 0:
                        cand[(mode, lam)] = mean(v)
            mode, lam = min(cand, key=cand.get)
            test = by_lam(runs, ds, frac, mode, "test_mse")
            mae = by_lam(runs, ds, frac, mode, "test_mae")
            old = {l: mean(v) for l, v in by_lam(runs, ds, frac, "official", "test_mse").items() if 0 < l <= 0.5}
            old_val = {l: mean(v) for l, v in by_lam(runs, ds, frac, "official", "val_mse").items() if 0 < l <= 0.5}
            old_lam = min(old_val, key=old_val.get) if old_val else None
            rows.append(dict(dataset=ds, frac=frac, schedule=mode, lam=lam, val_mse=round(cand[(mode, lam)], 4),
                             test_mse=round(mean(test[lam]), 4), test_std=round(stdev(test[lam]), 4),
                             test_mae=round(mean(mae[lam]), 4), lam0_test_mse=round(mean(test[0.0]), 4) if 0.0 in test else "",
                             old_lam=old_lam if old_lam is not None else "",
                             old_test_mse=round(old[old_lam], 4) if old_lam is not None else ""))
            print(f"{ds} {frac:g}: " + " | ".join(f"{m} λ={l:g} val {v:.4f}" for (m, l), v in sorted(cand.items()))
                  + f"\n   -> {mode} λ={lam:g}: test {mean(test[lam]):.4f} ± {stdev(test[lam]):.4f}"
                  + (f" (old protocol: official λ={old_lam:g}, test {old[old_lam]:.4f})" if old_lam is not None else ""))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
