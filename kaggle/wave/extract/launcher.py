# Wave-1 extraction of one new backbone on the 20k/10k subset (seed 0), 448 px, PCA-256, same output format as NB1.
# Step 1: pilot on 300 images (200 train / 100 val) -> automatic gate (self-checks, patch count, labels, size groups).
# Step 2 (only if the gate passes): the real run on both GPUs. Each image goes through the backbone once per run.
import os, sys, json, subprocess, shutil, time, glob, numpy as np
W = "/kaggle/working"; EXPECTED_PATCHES = (448 // PATCH) ** 2
def run(mode, workdir, override):
    os.makedirs(workdir, exist_ok=True)
    env = dict(os.environ, NB1_WORK=workdir, NB1_OVERRIDE=json.dumps(override))
    t0 = time.time(); r = subprocess.run([sys.executable, f"{W}/_extract_main.py"], env=env)
    print(f"[{mode}] return code {r.returncode} in {time.time() - t0:.0f}s", flush=True); return r.returncode
GATE = {"backbone": BACKBONE, "expected_patches": EXPECTED_PATCHES}
rc = run("pilot", f"{W}/_pilot", {"N_TRAIN": 200, "N_VAL": 100, "PCA_FIT_IMGS": 100})
try:
    R = json.load(open(f"{W}/_pilot/results_nb1_{BACKBONE}.json")); M = np.load(f"{W}/_pilot/feats_{BACKBONE}/meta.npz")
    ck = R["checks"]["selfcheck"]; A = M["val_maxarea"]; P = M["val_labels"].astype(bool)
    GATE.update({"rc": rc, "status": R["status"], "selfcheck_pass": ck["pass"], "fp16_cos": ck["fp16_vs_fp32_cls_cos_min"],
                 "preproc_cos": ck["gpu_vs_pil_preproc_cls_cos_min"], "n_patches": ck["n_patches"], "prefix": ck["prefix_tokens"], "dim": ck["dim"],
                 "mean": ck["mean"], "std": ck["std"], "pca_expl": R["checks"]["pca"]["explained_var_ratio"],
                 "train_imgs": int(M["train_labels"].shape[0]), "val_imgs": int(P.shape[0]), "imgs_without_label": int((M["train_labels"].sum(1) == 0).sum() + (P.sum(1) == 0).sum()),
                 "pos_pairs_small/medium/large": [int((P & (A < 1024)).sum()), int((P & (A >= 1024) & (A < 9216)).sum()), int((P & (A >= 9216)).sum())],
                 "nan_rows": sum(v["nan_rows"] for k in ["extract_train", "extract_val"] for v in R["checks"][k].values())})
    GATE["pass"] = bool(rc == 0 and GATE["status"] == "OK" and GATE["selfcheck_pass"] and GATE["n_patches"] == EXPECTED_PATCHES and GATE["nan_rows"] == 0
                        and GATE["train_imgs"] == 200 and GATE["val_imgs"] == 100 and GATE["imgs_without_label"] == 0 and min(GATE["pos_pairs_small/medium/large"]) > 0)
except Exception as e:
    GATE.update({"pass": False, "error": repr(e)})
print("PILOT GATE:", json.dumps(GATE, indent=1), flush=True)
json.dump(GATE, open(f"{W}/pilot_gate_{BACKBONE}.json", "w"), indent=1)
shutil.rmtree(f"{W}/_pilot", ignore_errors=True)
assert GATE["pass"], "pilot gate failed: real run not started"
rc = run("full", W, {})
assert rc == 0, "full run failed"
R = json.load(open(f"{W}/results_nb1_{BACKBONE}.json")); print("FULL:", R["status"], "output GB", R["output_GB"], "PCA expl", R["checks"]["pca"]["explained_var_ratio"],
                                                        "timings", R["timings"], "workers", {k: v.get("seconds") for k, v in R["workers"].items()})
for f in glob.glob(f"{W}/_*"):
    if os.path.isfile(f): os.remove(f)
