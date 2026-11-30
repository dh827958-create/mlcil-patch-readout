import os, sys, json, time, glob, subprocess, threading, traceback, csv
import numpy as np
DRYRUN = os.environ.get("NB2_DRYRUN") == "1"
WORK = os.environ.get("NB2_WORK", "/kaggle/working"); INPUT = os.environ.get("NB2_INPUT", "/kaggle/input")
os.chdir(WORK); sys.path.insert(0, WORK)
import torch
print("torch", torch.__version__, "gpus", torch.cuda.device_count())
if not DRYRUN: assert torch.cuda.device_count() >= 2, "need 2 GPUs"
c = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/meta.npz", recursive=True))
c = [x for x in c if globals().get("FEATS_HINT", "") in x] or c   # several feature sets mounted: pick the hinted one
assert len(c) >= 1, f"feats_{BACKBONE}/meta.npz not found under {INPUT}"
FEATS = os.path.dirname(c[0]); print("features:", FEATS, os.listdir(FEATS))
RES = {"backbone": BACKBONE, "feats": FEATS, "dryrun": DRYRUN, "config": dict(SEEDS=SEEDS, HOLDOUT_FRAC=HOLDOUT_FRAC,
       RP_DIMS=RP_DIMS, R_LAM=R_LAM, R_EPS=R_EPS, TOPK=TOPK, ALPHAS=ALPHAS), "checks": {}, "timings": {},
       "selected": {}, "failed": [], "notes": []}
FAILED = RES["failed"]
TAG = globals().get("RESULT_TAG", "nb2")
def save_res(): json.dump(RES, open(f"{WORK}/results_{TAG}_{BACKBONE}.json", "w"), indent=1, default=float)
class guard:
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.name}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.name] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.name)
        save_res(); return et is not None and et is not KeyboardInterrupt
META = dict(np.load(f"{FEATS}/meta.npz"))
PCA_D = np.load(f"{FEATS}/train_patch_pca.npy", mmap_mode="r").shape[2]
if PATCH_DIMS is None: PATCH_DIMS = sorted({PCA_D, min(128, PCA_D // 2 if DRYRUN else 128)}, reverse=True)
RES["config"]["PATCH_DIMS"] = PATCH_DIMS
print("train", META["train_labels"].shape, "val", META["val_labels"].shape, "PCA dim", PCA_D, "patch dims", PATCH_DIMS)
