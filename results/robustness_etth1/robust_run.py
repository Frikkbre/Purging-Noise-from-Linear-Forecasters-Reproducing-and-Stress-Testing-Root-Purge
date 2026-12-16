
import os, sys, runpy
import numpy as np
rp = os.environ["RP_DIR"]
sys.path[:0] = [os.path.join(rp, "linear_model"), rp, os.path.join(rp, "genTS"), os.path.join(rp, "genTS", "external", "tslib")]
frac, noise, nseed = float(os.environ["RP_TRAIN_FRAC"]), float(os.environ["RP_NOISE"]), int(os.environ["RP_NOISE_SEED"])

from genTS.external.tslib.data_provider import data_factory      # the module run_forecasting.py uses
_official = data_factory.data_provider

def data_provider(args, flag):
    ds, dl = _official(args, flag)
    if flag == "train":
        n = len(ds.data_x)
        if frac < 1:                                               # keep the most recent part of the training period
            keep = int(round(frac * n))
            ds.data_x, ds.data_y, ds.data_stamp = ds.data_x[-keep:], ds.data_y[-keep:], ds.data_stamp[-keep:]
        if noise > 0:                                              # noisy observations of the (z-scored) training series
            eps = np.random.default_rng(nseed).standard_normal(ds.data_x.shape) * noise
            ds.data_x = ds.data_x + eps
            ds.data_y = ds.data_x                                  # inputs and targets come from the same noisy series
        print(f"[robustness] train rows {n} -> {len(ds.data_x)}, noise std {noise}, train windows {len(ds)}", flush=True)
    return ds, dl

data_factory.data_provider = data_provider
script = os.path.join(rp, "linear_model", "run_forecasting.py")
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
