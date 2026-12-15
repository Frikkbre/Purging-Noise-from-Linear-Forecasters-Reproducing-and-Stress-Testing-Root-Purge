
import sys, torch, numpy as np
torch.set_num_threads(1)
ckpt, model, L, H, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sd = torch.load(ckpt, map_location="cpu")
x = torch.eye(L, dtype=torch.float64).unsqueeze(-1)               # L inputs e_k, shape (L, L, 1)
m = x.mean(1, keepdim=True); xc = x - m                           # instance norm, as in RootPurgeModel
prefix = "l1" if model == "BaseLinearModel" else "freq_lin"
keys = sorted([k for k in sd if k.startswith(prefix + ".")], key=lambda k: int(k.split(".")[1]))  # individual=True: one map per channel
Ws = []
for k in keys:
    if model == "BaseLinearModel":
        y = xc[..., 0] @ sd[k].double().T
    else:                                                         # SpecLinear forward, as in the official code
        w = sd[k].to(torch.complex128)
        spec = torch.fft.rfft(xc[..., 0], dim=1)                  # (L, L//2+1)
        y = torch.fft.irfft(spec @ w.T, dim=1) * ((L + H) / L)
        y = y[:, -H:]
    Ws.append((y + m[..., 0]).numpy())                            # x @ W_eff = forecast
np.save(out, np.stack(Ws).astype(np.float32))
