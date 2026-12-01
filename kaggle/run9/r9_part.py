# RUN 9 A, pass 1 (part notebook): every learning image of the parts PARTS (image_id mod NPARTS) through the backbone once (448x448 stretch); the
# r9_worker statistics per part, grouped by B0-C10 first-appearance task, plus holdout and all. Nothing else is stored (no patch, no feature).
import os, sys, json, time, glob, subprocess, threading, traceback, hashlib, base64, io
import numpy as np
DRYRUN = os.environ.get("NB2_DRYRUN") == "1"; WORK = os.environ.get("NB2_WORK", "/kaggle/working"); INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); os.chdir(WORK)
if not DRYRUN: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
import torch, timm
RES = {"run": "9A-pass1", "backbone": BACKBONE, "parts": PARTS, "nparts": NPARTS, "commit": COMMIT, "versions": {"torch": torch.__version__, "timm": timm.__version__}, "checks": {}, "timings": {}, "failed": [], "workers": {}}
FAILED = RES["failed"]; TAG = "-".join(map(str, PARTS))
def save_res(): json.dump(RES, open(f"{WORK}/results_run9_part_{TAG}_{BACKBONE}.json", "w"), indent=1, default=float)
class guard:
    def __init__(self, n): self.n = n
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.n}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.n] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.n)
        save_res(); return et is not None and et is not KeyboardInterrupt
exec(open(f"{WORK}/f0_common.py").read())
FIRST = L["full_first_B0-C10"]; HOLDM = np.isin(TR, L["full_hold_ids"]); D9 = 8192 if not DRYRUN else 128
NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
with guard("pass1"):
    procs, jobs = [], []
    for gpu, p in enumerate(PARTS):
        rows = np.where((TR % NPARTS) == p)[0]; np.save(f"{WORK}/r9_ids_p{p}.npy", TR[rows])
        for k, a in (("labels", Ytr[rows].astype(np.uint8)), ("groups", FIRST[rows].astype(np.int8)), ("hold", HOLDM[rows])): np.save(f"{WORK}/_r9_{k}_{p}.npy", a)
        fl = f"{WORK}/_r9_files_{p}.json"; json.dump([fname("train2014", i) for i in TR[rows]], open(fl, "w"))
        job = dict(mode="stats", model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"p{p}", out=f"{WORK}/r9_p{p}", files=fl, labels=f"{WORK}/_r9_labels_{p}.npy",
                   groups=f"{WORK}/_r9_groups_{p}.npy", hold=f"{WORK}/_r9_hold_{p}.npy", n_groups=8, D=D9)
        jf = f"{WORK}/_r9_job_{p}.json"; json.dump(job, open(jf, "w")); jobs.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        pr = subprocess.Popen([sys.executable, f"{WORK}/r9_worker.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
        RES[f"n_p{p}"] = {"images": int(len(rows)), "hold": int(HOLDM[rows].sum()), "per_group": np.bincount(FIRST[rows], minlength=8).tolist()}
    rcs = [pr.wait() for pr in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"worker rc {rcs}"
    for j in jobs: RES["workers"][j["tag"]] = json.load(open(j["out"] + ".stats.json"))
for f in glob.glob(f"{WORK}/_r9_*"): os.remove(f)
RES["output_GB"] = round(sum(os.path.getsize(f) for f in glob.glob(f"{WORK}/r9_p*.npz")) / 1e9, 2); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"], RES["output_GB"], "GB")
