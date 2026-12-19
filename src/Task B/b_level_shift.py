"""Task B, failure cases: do the book regularisers / CNN handle level shifts better than Root Purge?

Same diagnosis as the C failure atlas: for every test window the level shift is |mean(y) - mean(x)|
(target mean minus look-back mean, averaged over channels, z units). Instance normalisation assumes the
future level equals the look-back mean, so large shifts are where every model here is blind.

Models (clean training data, seed 2021, L = 720):
  OLS, Ridge (alpha from the cached B run), Linear ES and 1D CNN ES (retrained here with the B settings,
  because the B runs did not store per-window predictions), Linear+CNN average, and the authors'
  time-domain linear model with lambda = 0 (GD) and lambda = 0.5 (Root Purge), from the weights saved by
  the E/D notebooks (results/official*/weights/). Only seed 2021 weights exist, hence one seed.

Per-window squared errors are cached in results/task_b/level_shift/{ds}_H{H}.npz.
"""
import json

import numpy as np
import pandas as pd

import b_models as bm
import forecast_lib as fl

MODELS = ["OLS", "Ridge", "Linear ES", "1D CNN", "Linear + CNN", "Linear GD λ=0 (authors)", "Root Purge (authors)"]
SEED = 2021
RP_LAMBDA = 0.5


def window_errors(ds, H, steps=5000, lr_lin=5e-4, lr_cnn=3e-4, wd_cnn=1e-3, device=None, log=print):
    out_dir = fl.ROOT / "results" / "task_b" / "level_shift"
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{ds}_H{H}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["shift"], {m: z[m] for m in MODELS if m in z.files}, json.loads(str(z["meta"]))
    s = fl.load(ds, L=720)
    tr, va, te = s.segment("train"), s.segment("val"), s.segment("test")
    X, Y = fl.windows(te, s.L, H)
    Xd, Y = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float32)
    shift = np.abs(Y.mean(-1) - Xd.mean(-1)).mean(-1)
    run = json.loads((fl.ROOT / "results" / "task_b" / "runs" / f"{ds}_H{H}_sig0_frac1_seed{SEED}.json").read_text())
    alpha = run["ridge"]["alpha"]
    cf = fl.fit_closed_form(s, H, train_seg=tr, alphas=sorted({0.0, alpha}))
    P = {"OLS": fl.predict(cf[("ridge", 0.0)], X), "Ridge": fl.predict(cf[("ridge", alpha)], X)}
    for name, lam in [("Linear GD λ=0 (authors)", 0.0), ("Root Purge (authors)", RP_LAMBDA)]:
        W = fl.load_official(ds, "BaseLinearModel", H, lam, SEED)
        if W is not None:
            P[name] = fl.predict(W, X)
    n_maps = s.series.shape[1] if fl.INDIVIDUAL[ds] else 1
    lin, P["Linear ES"], _ = bm.train(bm.LinearCI(s.L, H, n_maps), tr, va, te, s.L, H, seed=SEED, steps=steps,
                                     lr=lr_lin, device=device)
    cnn, P["1D CNN"], _ = bm.train(bm.CNN1D(s.L, H), tr, va, te, s.L, H, seed=SEED, steps=steps,
                                  lr=lr_cnn, weight_decay=wd_cnn, device=device)
    P["Linear + CNN"] = (P["Linear ES"] + P["1D CNN"]) / 2
    err = {m: ((p - Y) ** 2).mean(axis=(1, 2)) for m, p in P.items()}
    meta = dict(ridge_alpha=alpha, lin_es_mse_here=lin["es"]["test_mse"], lin_es_mse_b_run=run["lin_es"]["test_mse"],
                cnn_es_mse_here=cnn["es"]["test_mse"], cnn_es_mse_b_run=run["cnn_es"]["test_mse"])
    log(f"{ds} H={H}: retrained lin ES {meta['lin_es_mse_here']:.4f} (B run {meta['lin_es_mse_b_run']:.4f}), "
        f"CNN {meta['cnn_es_mse_here']:.4f} (B run {meta['cnn_es_mse_b_run']:.4f})")
    np.savez(f, shift=shift, meta=json.dumps(meta), **err)
    return shift, err, meta


def by_quintile(ds, H, shift, err):
    """Mean test MSE per level-shift quintile, plus each model's MSE relative to Root Purge in the
    most-shifted fifth (Q5) and in the other four fifths (Q1-4)."""
    q = pd.qcut(shift, 5, labels=["Q1 (stable)", "Q2", "Q3", "Q4", "Q5 (shifted)"])
    rows = []
    rp = err.get("Root Purge (authors)")
    top = (q == "Q5 (shifted)")
    for m, e in err.items():
        r = dict(dataset=ds, H=H, model=m, all=e.mean(), **pd.Series(e).groupby(q, observed=True).mean().to_dict())
        if rp is not None:
            r["vs_RP_Q1-4_pct"] = 100 * (e[~top].mean() / rp[~top].mean() - 1)
            r["vs_RP_Q5_pct"] = 100 * (e[top].mean() / rp[top].mean() - 1)
            r["windows_better_than_RP_Q5"] = float((e[top] < rp[top]).mean())
        rows.append(r)
    return pd.DataFrame(rows)
