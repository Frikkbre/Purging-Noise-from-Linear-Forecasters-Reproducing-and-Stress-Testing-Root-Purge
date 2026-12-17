"""Gradient-trained forecasters for the B/A notebooks: a channel-independent linear model and a small 1D CNN,
trained with Adam at a constant learning rate, keeping both the early-stopped (best validation) and the
final model so that early stopping can be tested as a regulariser (book ch. 4).

Both models use instance normalisation (subtract the look-back mean, add it back to the forecast), as in the
official RootPurge code, so they are comparable with OLS / ridge / Root Purge.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LinearCI(nn.Module):
    """x (B, L) -> (B, H). One map shared by all channels, or one per channel (`n_maps` = C)."""

    def __init__(self, L, H, n_maps=1):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(n_maps, L, H))
        nn.init.uniform_(self.W, -1 / np.sqrt(L), 1 / np.sqrt(L))     # nn.Linear's default range
        self.n_maps = n_maps

    def forward(self, x, c):
        m = x.mean(1, keepdim=True)
        W = self.W[0] if self.n_maps == 1 else None
        y = (x - m) @ W if W is not None else torch.einsum("bl,blh->bh", x - m, self.W[c])
        return y + m


class CNN1D(nn.Module):
    """Small 1D CNN forecaster (book ch. 13): three strided convolutions, then a linear read-out.
    Shared by all channels (channel-independent). About 71 k parameters for L = 720, H = 96.
    Dropout 0.3 and weight decay (set in the notebook) are needed: without them it overfits ETTh1 within ~100 steps."""

    def __init__(self, L, H, width=16, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, width // 2, kernel_size=8, stride=4), nn.GELU(),
            nn.Conv1d(width // 2, width, kernel_size=5, stride=2, padding=2), nn.GELU(),
            nn.Conv1d(width, width, kernel_size=5, stride=2, padding=2), nn.GELU(),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_flat = self.net(torch.zeros(1, 1, L)).numel()
        self.head = nn.Linear(n_flat, H)

    def forward(self, x, c=None):
        m = x.mean(1, keepdim=True)
        z = self.net((x - m).unsqueeze(1)).flatten(1)
        return self.head(z) + m


class WindowSampler:
    """Random (window, channel) pairs from a (T, C) series, without materialising all windows."""

    def __init__(self, seg, L, H, device, stride=1):
        self.seg = torch.as_tensor(np.ascontiguousarray(seg), dtype=torch.float32, device=device)
        self.L, self.H = L, H
        self.n = (seg.shape[0] - L - H) // stride + 1
        self.stride, self.C = stride, seg.shape[1]
        self.offs = torch.arange(L + H, device=device)

    def __len__(self):
        return self.n * self.C

    def batch(self, idx):
        t, c = (idx // self.C) * self.stride, idx % self.C
        w = self.seg[t[:, None] + self.offs[None, :], c[:, None]]       # (B, L+H)
        return w[:, :self.L], w[:, self.L:], c

    def all_batches(self, bs=4096):
        for i in range(0, len(self), bs):
            yield self.batch(torch.arange(i, min(i + bs, len(self)), device=self.seg.device))


@torch.no_grad()
def evaluate(model, sampler, return_pred=False):
    model.eval()
    se = ae = n = 0.0
    preds = []
    for x, y, c in sampler.all_batches():
        p = model(x, c)
        se += ((p - y) ** 2).sum().item(); ae += (p - y).abs().sum().item(); n += y.numel()
        if return_pred:
            preds.append(p.cpu().numpy().astype(np.float32))
    model.train()
    out = (se / n, ae / n)
    if return_pred:
        P = np.concatenate(preds)                                       # rows ordered (window, channel)
        out = out + (P.reshape(-1, sampler.C, sampler.H),)
    return out


def train(model, train_seg, val_seg, test_seg, L, H, *, seed, steps=5000, batch=256, lr=5e-4,
          eval_every=100, val_stride=4, device=None, weight_decay=0.0, log=None):
    """Adam at a constant learning rate for `steps` steps. Every `eval_every` steps the validation MSE is
    computed (on every `val_stride`-th window, to save time). Returns metrics and test predictions for
    (a) the checkpoint with the lowest validation MSE (early stopping) and (b) the final model."""
    device = device or pick_device()
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(device)
    tr = WindowSampler(train_seg, L, H, device)
    va = WindowSampler(val_seg, L, H, device, stride=val_stride)
    te = WindowSampler(test_seg, L, H, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_step, curve = np.inf, None, 0, []
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(tr), (batch,), generator=g).to(device)
        x, y, c = tr.batch(idx)
        loss = ((model(x, c) - y) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % eval_every == 0 or step == steps:
            v = evaluate(model, va)[0]
            curve.append((step, float(loss.item()), v))
            if v < best:
                best, best_step, best_state = v, step, copy.deepcopy(model.state_dict())
            if log and step % (eval_every * 10) == 0:
                log(f"  step {step}: train {loss.item():.4f} val {v:.4f} (best {best:.4f} @ {best_step})")
    mse_f, mae_f, pred_f = evaluate(model, te, return_pred=True)
    val_f = curve[-1][2]
    model.load_state_dict(best_state)
    mse_es, mae_es, pred_es = evaluate(model, te, return_pred=True)
    return dict(es=dict(test_mse=mse_es, test_mae=mae_es, val_mse=best, step=best_step),
                final=dict(test_mse=mse_f, test_mae=mae_f, val_mse=val_f, step=steps),
                curve=curve, seconds=time.time() - t0,
                n_params=sum(p.numel() for p in model.parameters())), pred_es, pred_f
