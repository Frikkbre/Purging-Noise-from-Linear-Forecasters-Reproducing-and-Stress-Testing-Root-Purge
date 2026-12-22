# Wrapper for the low-data reruns with a step-based learning-rate schedule (copied from results/robustness_etth1_steplr).
# Same data handling as results/robustness_etth1/robust_run.py (keep the most recent fraction of the training rows).
import os, sys, runpy
import numpy as np
np.Inf = np.inf  # numpy 2 removed np.Inf, used by the official EarlyStopping
rp = os.environ["RP_DIR"]
sys.path[:0] = [os.path.join(rp, "linear_model"), rp, os.path.join(rp, "genTS"), os.path.join(rp, "genTS", "external", "tslib")]
frac = float(os.environ["RP_TRAIN_FRAC"])
from genTS.external.tslib.data_provider import data_factory
_official = data_factory.data_provider
def data_provider(args, flag):
    ds, dl = _official(args, flag)
    if flag == "train":
        n = len(ds.data_x)
        if frac < 1:
            keep = int(round(frac * n))
            ds.data_x, ds.data_y, ds.data_stamp = ds.data_x[-keep:], ds.data_y[-keep:], ds.data_stamp[-keep:]
        print(f"[robustness] train rows {n} -> {len(ds.data_x)}, train windows {len(ds)}, lr mode {os.environ.get('RP_LR_MODE')}", flush=True)
    return ds, dl
data_factory.data_provider = data_provider
script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_forecasting_steplr.py")  # modified copy next to this file; external/RootPurge is untouched
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
