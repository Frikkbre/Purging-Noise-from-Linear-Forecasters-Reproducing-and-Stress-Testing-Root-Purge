
import sys, torch, numpy as np
ckpt, model, L, H, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sd = torch.load(ckpt, map_location="cpu")
x = torch.eye(L, dtype=torch.float64).unsqueeze(-1)                   # L inputs e_k, shape (L, L, 1)
m = x.mean(1, keepdim=True); xc = x - m                               # instance norm, as in RootPurgeModel
if model == "BaseLinearModel":
    y = xc[..., 0] @ sd["l1.weight"].double().T
else:                                                                 # SpecLinear forward, copied from the official code
    w = sd["freq_lin.weight"].to(torch.complex128)
    spec = torch.fft.rfft(xc, dim=1)                                  # (L, L//2+1, 1)
    ys = (spec.permute(0, 2, 1) @ w.T).permute(0, 2, 1)
    y = torch.fft.irfft(ys, dim=1) * ((L + H) / L)
    y = y[:, -H:, 0]
W_eff = (y + m[..., 0]).numpy()                                       # row k = forecast for input e_k  =>  x @ W_eff
np.save(out, W_eff)
