"""Shared helpers for the C/B/A notebooks: data splits, closed-form linear forecasters,
characteristic roots, and prediction intervals.

Conventions follow the official RootPurge code (external/RootPurge), so numbers are comparable
with the E/D notebooks:
  * ETTh1: 12/4/4-month train/val/test borders; Weather ("custom"): 70/10/20 split.
  * z-scoring fitted on the training part only; metrics are on z-scored data.
  * channel-independent linear map with instance normalisation (subtract the look-back mean).
    ETTh1 uses one map shared by all channels; Weather uses one map per channel
    (``--individual True`` in the official Weather scripts).
  * every map is stored as its *effective* weight W_eff (L x H), so that forecast = x @ W_eff
    for a raw (z-scored, not instance-normalised) look-back window x.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "datasets").is_dir())   # repo root
DATA = {
    "ETTh1": ROOT / "datasets" / "time_series" / "ETT-small" / "ETTh1.csv",
    "weather": ROOT / "datasets" / "time_series" / "weather" / "weather.csv",
}
INDIVIDUAL = {"ETTh1": False, "weather": True}   # one map per channel?


# ----------------------------------------------------------------------------- data
@dataclass
class Split:
    name: str
    series: np.ndarray        # (T, C) z-scored, whole series
    borders: dict             # part -> (start, end) row range of the *targets'* segment, official borders
    columns: list
    dates: pd.DatetimeIndex
    L: int

    def segment(self, part: str) -> np.ndarray:
        """Rows used to build windows for a part: look-back context + the part itself (official border1/border2)."""
        s, e = self.borders[part]
        return self.series[max(0, s - self.L):e] if part != "train" else self.series[s:e]

    def target_dates(self, part: str, H: int) -> pd.DatetimeIndex:
        """Date of the first forecast step of every window in a part."""
        s, e = self.borders[part]
        start = s if part != "train" else s + self.L
        n = e - start - H + 1
        return self.dates[start:start + n]


def load(name: str, L: int = 720) -> Split:
    df = pd.read_csv(DATA[name])
    cols = [c for c in df.columns if c not in ("date", "OT")] + ["OT"]   # official column order (OT last)
    raw = df[cols].to_numpy(dtype=np.float64)
    if name.startswith("ETTh"):
        b = [0, 12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        raw = raw[:b[3]]
        borders = {"train": (b[0], b[1]), "val": (b[1], b[2]), "test": (b[2], b[3])}
    else:
        n = len(raw)
        n_train, n_test = int(n * 0.7), int(n * 0.2)
        n_val = n - n_train - n_test
        borders = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n - n_test, n)}
    tr = raw[borders["train"][0]:borders["train"][1]]
    mu, sd = tr.mean(0), tr.std(0)
    sd[sd == 0] = 1.0
    dates = pd.to_datetime(df["date"].iloc[:len(raw)])
    return Split(name, (raw - mu) / sd, borders, cols, pd.DatetimeIndex(dates), L)


def windows(seg: np.ndarray, L: int, H: int):
    """Sliding windows (views, no copy). Returns X (N, C, L) and Y (N, C, H)."""
    w = sliding_window_view(seg, L + H, axis=0)          # (N, C, L+H)
    return w[..., :L], w[..., L:]


def add_noise(seg: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma <= 0:
        return seg
    return seg + np.random.default_rng(seed).normal(0.0, sigma, seg.shape)


def perturb_train(seg: np.ndarray, frac: float = 1.0, sigma: float = 0.0, seed: int = 0) -> np.ndarray:
    """The robustness perturbation of the D notebooks (robust_run.py): keep the most recent `frac` of the
    training *rows*, then add N(0, sigma^2) noise from default_rng(seed) to the whole kept series."""
    if frac < 1:
        seg = seg[-int(round(frac * len(seg))):]
    if sigma > 0:
        seg = seg + np.random.default_rng(seed).standard_normal(seg.shape) * sigma
    return seg


def take_fraction(seg: np.ndarray, frac: float, L: int, H: int) -> np.ndarray:
    """Keep the *last* fraction of the training windows (closest to validation), as in the paper's data scaling."""
    if frac >= 1:
        return seg
    n_win = seg.shape[0] - L - H + 1
    keep = max(1, int(round(n_win * frac)))
    return seg[n_win - keep:]


# ----------------------------------------------------------------------------- closed-form models
def _channel_blocks(X, Y, individual: bool):
    """Yield (channel index or None, X2d, Y2d) blocks: per channel, or all channels stacked."""
    if individual:
        for c in range(X.shape[1]):
            yield c, X[:, c, :], Y[:, c, :]
    else:
        yield None, X.reshape(-1, X.shape[-1]), Y.reshape(-1, Y.shape[-1])


def gram(X2, Y2, chunk: int = 8192):
    """Instance-normalised normal equations: (Xc'Xc, Xc'Yc), accumulated in chunks (float64)."""
    L, H = X2.shape[1], Y2.shape[1]
    A, B = np.zeros((L, L)), np.zeros((L, H))
    for i in range(0, len(X2), chunk):
        x = np.asarray(X2[i:i + chunk], dtype=np.float64)
        y = np.asarray(Y2[i:i + chunk], dtype=np.float64)
        m = x.mean(1, keepdims=True)
        xc, yc = x - m, y - m
        A += xc.T @ xc
        B += xc.T @ yc
    return A, B


def effective(W: np.ndarray) -> np.ndarray:
    """Fold instance normalisation into the map: (x - m) W + m  ==  x @ W_eff."""
    L, H = W.shape
    return W + np.ones((L, 1)) @ (np.ones((1, H)) - np.ones((1, L)) @ W) / L


def solve_ridge(A, B, alpha: float = 0.0):
    """Ridge on the instance-normalised data; alpha is relative to the mean diagonal of A.
    alpha = 0 is OLS (with a tiny jitter: the centred Gram matrix is singular along the all-ones direction)."""
    L = A.shape[0]
    lam = alpha * np.trace(A) / L + 1e-8 * np.trace(A) / L
    return np.linalg.solve(A + lam * np.eye(L), B)


def rrr_basis(A, W):
    """Right singular vectors of the fitted training outputs Xc W (eigvecs of W' A W), largest first."""
    evals, V = np.linalg.eigh(W.T @ A @ W)
    return V[:, np.argsort(evals)[::-1]]


def fit_closed_form(split: Split, H: int, train_seg=None, alphas=(0.0,), ranks=None):
    """Fit OLS / ridge / RRR maps. Returns dict key -> W_eff with shape (L,H) or (C,L,H).

    keys: ("ridge", alpha) for every alpha, and ("rrr", rank) for every rank (RRR on top of OLS)."""
    L = split.L
    seg = split.segment("train") if train_seg is None else train_seg
    X, Y = windows(seg, L, H)
    indiv = INDIVIDUAL[split.name]
    out = {}
    for c, X2, Y2 in _channel_blocks(X, Y, indiv):
        A, B = gram(X2, Y2)
        res = {("ridge", a): solve_ridge(A, B, a) for a in alphas}
        if ranks:
            W0 = res[("ridge", 0.0)] if ("ridge", 0.0) in res else solve_ridge(A, B, 0.0)
            V = rrr_basis(A, W0)
            for r in ranks:
                Vr = V[:, :r]
                res[("rrr", r)] = W0 @ Vr @ Vr.T
        for k, W in res.items():
            out.setdefault(k, []).append(effective(W))
    return {k: (np.stack(v) if indiv else v[0]) for k, v in out.items()}


def predict(W_eff: np.ndarray, X: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """X (N, C, L) -> forecasts (N, C, H). W_eff is (L, H) shared or (C, L, H) per channel."""
    N, C, L = X.shape
    H = W_eff.shape[-1]
    out = np.empty((N, C, H), dtype=np.float32)
    for i in range(0, N, chunk):
        x = np.asarray(X[i:i + chunk], dtype=np.float64)
        if W_eff.ndim == 2:
            out[i:i + chunk] = x @ W_eff
        else:
            out[i:i + chunk] = np.einsum("ncl,clh->nch", x, W_eff)
    return out


def errors(split: Split, W_eff, part: str, H: int):
    """Forecasts and targets for a part. Returns (pred, true), both (N, C, H)."""
    X, Y = windows(split.segment(part), split.L, H)
    return predict(W_eff, X), np.asarray(Y, dtype=np.float32)


def mse_mae(pred, true):
    e = pred - true
    return float(np.mean(e ** 2)), float(np.mean(np.abs(e)))


def load_official(name: str, model: str, H: int, lam: float, seed: int = 2021):
    """Effective weights extracted from the authors' checkpoints by the E/D notebooks (None if not run yet)."""
    sub = "official" if name == "ETTh1" else "official_weather"
    f = ROOT / "results" / sub / "weights" / f"{model}_H{H}_lam{lam}_seed{seed}.npy"
    return np.load(f).astype(np.float64) if f.exists() else None


# ----------------------------------------------------------------------------- characteristic roots
def char_roots(w_col: np.ndarray, j: int = 1) -> np.ndarray:
    """Roots of P_j(r) = r^{L+j-1} - sum_i W_ij r^{L-i} (paper Prop. 16) for column j (1-based).
    For j = 1 this is the AR(L) characteristic polynomial r^L - w_1 r^{L-1} - ... - w_L, where w_1 multiplies
    the oldest input. np.roots wants the highest power first."""
    L = len(w_col)
    # x @ w: w[0] multiplies the oldest value x_{t-L+1}, w[L-1] the newest x_t.
    # one-step recurrence x_{t+1} = sum_k a_k x_{t+1-k} with a_k = w[L-k]
    a = w_col[::-1]
    coeffs = np.concatenate([[1.0], -a, np.zeros(j - 1)])
    return np.roots(coeffs)


def root_freq(roots: np.ndarray, period: float = 24.0) -> np.ndarray:
    """Root angle as cycles per `period` steps (cycles per day for hourly data, period = 24)."""
    return np.abs(np.angle(roots)) / (2 * np.pi) * period


def chamfer(r1: np.ndarray, r2: np.ndarray) -> float:
    """Symmetric mean nearest-neighbour distance between two root sets in the complex plane."""
    d = np.abs(r1[:, None] - r2[None, :])
    return float(0.5 * (d.min(1).mean() + d.min(0).mean()))


# ----------------------------------------------------------------------------- prediction intervals
def conformal_halfwidth(res_val: np.ndarray, alpha: float) -> np.ndarray:
    """Split-conformal half-width per (channel, step) from validation residuals (N, C, H):
    the ceil((n+1)(1-alpha))/n empirical quantile of |residual|."""
    n = res_val.shape[0]
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(np.abs(res_val), q, axis=0)


def quantile_band(res_val: np.ndarray, alpha: float):
    """Asymmetric band per (channel, step): [q_{alpha/2}, q_{1-alpha/2}] of the signed validation residuals."""
    return np.quantile(res_val, alpha / 2, axis=0), np.quantile(res_val, 1 - alpha / 2, axis=0)
