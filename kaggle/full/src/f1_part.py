# Full-COCO PART notebook: parts PARTS of NPARTS (image_id mod NPARTS), one GPU per part, each image through the backbone ONCE.
# MODE "gate": the 20k subset + old val (gate of section 4: original NB4/NB6 splits AND the new fixed per-image holdout).
# MODE "full": train (72,081) + old val + unused val + test-C.
import os, sys, json, time, glob, subprocess, threading, traceback, hashlib, base64, io, shutil
import numpy as np
DRYRUN = os.environ.get("NB1_DRYRUN") == "1"; WORK = os.environ.get("NB1_WORK", "/kaggle/working"); INPUT = os.environ.get("NB1_INPUT", "/kaggle/input"); os.chdir(WORK)
if not DRYRUN: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
import torch, timm
RES = {"backbone": BACKBONE, "model": MODEL, "mode": MODE, "nparts": NPARTS, "parts": PARTS, "fp32": FP32, "dryrun": DRYRUN,
       "versions": {"torch": torch.__version__, "timm": timm.__version__}, "commit": COMMIT, "checks": {}, "timings": {}, "workers": {}, "failed": [], "notes": []}
FAILED = RES["failed"]; TAG = f"part_{MODE}_{'-'.join(map(str, PARTS))}"
def save_res(): json.dump(RES, open(f"{WORK}/results_{TAG}_{BACKBONE}.json", "w"), indent=1, default=float)
class guard:
    def __init__(self, n): self.n = n
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.n}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.n] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.n)
        save_res(); return et is not None and et is not KeyboardInterrupt
print("torch", torch.__version__, "timm", timm.__version__, "gpus", torch.cuda.device_count())
exec(open(f"{WORK}/f0_common.py").read())
PCA_F = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/pca.npz", recursive=True)); PCA_F = [x for x in PCA_F if FEATS_HINT in x] or PCA_F; PCA_F = PCA_F[0]
RES["pca"] = {"file": PCA_F, "sha256": hashlib.sha256(open(PCA_F, "rb").read()).hexdigest()}; print("PCA", RES["pca"])
# ---------- per part file lists ----------
def part_lists(p):
    m = lambda a: (a % NPARTS) == p
    tr, va, tc = TR[m(TR)], VAL[m(VAL)], TC[m(TC)]
    files = [fname("train2014", i) for i in tr] + [fname("val2014", i) for i in va] + [fname("train2014", i) for i in tc]
    split = ["train"] * len(tr) + ["val"] * len(va) + ["testc"] * len(tc)
    keep = np.concatenate([KEEP_TR[m(TR)], np.ones(len(va) + len(tc), bool)])
    return dict(files=files, split=split, keep=keep, ids={"train": tr, "val": va, "testc": tc}, bm=BMAT[m(TR)], y=Ytr[m(TR)].astype(np.uint8))
PL = {p: part_lists(p) for p in PARTS}
WORKER = f"{WORK}/worker_nb1.py"; NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
NPI = (IMG_SIZE // PATCH) ** 2; DMOD = 768 if not DRYRUN else None
with guard("disk_estimate"):
    pca_dim = np.load(PCA_F)["W"].shape[1]; dm = np.load(PCA_F)["W"].shape[0]; need = 0
    for p, d in PL.items():
        need += int(d["keep"].sum()) * NPI * pca_dim * 2 + len(d["files"]) * 2 * dm * 2 + len(d["ids"]["train"]) * pca_dim * 8
        need += len(BN) * ((2 * dm) * (2 * dm + 1) // 2 * 8 + 2 * dm * 80 * 8 + pca_dim * pca_dim * 8 + 80 * pca_dim * 8 + 2 * dm * 8 + 4096)
    RES["checks"]["disk"] = {"need_GB": round(need / 1e9, 2), "need_GiB": round(need / 2 ** 30, 2), "free_GB": round(shutil.disk_usage(WORK).free / 1e9, 2), "limit_GB": 18}
    print("output estimate", RES["checks"]["disk"]); assert need < 18e9, "estimated output above 18 GB: stop and report"
assert "disk_estimate" not in FAILED, "disk: stop"
def run(mode, jobs_by_gpu, tag):
    procs, jobs = [], []
    for g, extra in jobs_by_gpu.items():
        job = dict(mode=mode, model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, fp32=FP32, tag=f"{tag}:g{g}", out=f"{WORK}/_out_{tag}_{g}.json", row0=0, **extra)
        jf = f"{WORK}/_job_{tag}_{g}.json"; json.dump(job, open(jf, "w")); jobs.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        pr = subprocess.Popen([sys.executable, WORKER, jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda pr=pr: [print(l, end="", flush=True) for l in pr.stdout], daemon=True).start(); procs.append(pr)
    rcs = [pr.wait() for pr in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"{tag}: worker rc {rcs}"
    for j in jobs: RES["workers"][j["tag"]] = json.load(open(j["out"] + ".stats.json"))
    return jobs
def part_job(p, d, sl, outdir):
    fl = f"{WORK}/_files_{p}.json"; json.dump(d["files"][sl], open(fl, "w"))
    np.save(f"{WORK}/_keep_{p}.npy", d["keep"][sl]); ntr = sum(1 for x in d["split"][sl] if x == "train")
    np.save(f"{WORK}/_bm_{p}.npy", d["bm"][:ntr]); np.save(f"{WORK}/_y_{p}.npy", d["y"][:ntr])
    return dict(files=fl, split_of=d["split"][sl], keep=f"{WORK}/_keep_{p}.npy", blocks=f"{WORK}/_bm_{p}.npy", labels=f"{WORK}/_y_{p}.npy",
                block_names=BN, pca=PCA_F, outdir=outdir)
with guard("selfcheck"):
    fl = f"{WORK}/_files_check.json"; json.dump(PL[PARTS[0]]["files"][:16], open(fl, "w"))
    j = run("check", {0: dict(files=fl)}, "check")[0]; ck = json.load(open(j["out"]))
    ck["pass"] = ck["fp16_vs_fp32_cls_cos_min"] > 0.995 and ck["gpu_vs_pil_preproc_cls_cos_min"] > 0.98 and ck["n_patches"] == NPI
    RES["checks"]["selfcheck"] = ck; print("selfcheck", ck); assert ck["pass"]
assert "selfcheck" not in FAILED, "self-check failed: stop"
with guard("pilot"):   # 300 images (150 per GPU) through the same part pipeline, into a scratch dir that is deleted
    npil = 150 if not DRYRUN else 6
    jobs = {g: part_job(p, PL[p], slice(0, npil), f"{WORK}/_pilot/p{p}") for g, p in enumerate(PARTS)}
    run("part", jobs, "pilot"); pil = {k: v for k, v in RES["workers"].items() if k.startswith("pilot")}
    RES["checks"]["pilot"] = {k: {"img_s": v["images"] / max(v["seconds"], 1e-9), "nonfinite": v["nonfinite_fp16"], "abs_over_65000": v["abs_over_65000"]} for k, v in pil.items()}
    print("pilot", RES["checks"]["pilot"]); shutil.rmtree(f"{WORK}/_pilot")
    assert all(v["nonfinite"] == 0 for v in RES["checks"]["pilot"].values())
assert "pilot" not in FAILED, "pilot failed: stop"
with guard("parts"):
    jobs = {g: part_job(p, PL[p], slice(None), f"{WORK}/p{p}") for g, p in enumerate(PARTS)}
    run("part", jobs, "part")
assert "parts" not in FAILED, "parts failed: stop"
with guard("inventory"):
    for g, p in enumerate(PARTS):
        d = PL[p]; od = f"{WORK}/p{p}"; inv = {"part": p, "nparts": NPARTS, "mode": MODE, "backbone": BACKBONE, "model": MODEL, "fp32": FP32, "lists_sha256": RES["lists_sha256"],
                                            "pca_sha256": RES["pca"]["sha256"], "block_names": BN, "commit": COMMIT, "worker": RES["workers"][f"part:g{g}"]}
        for sp, ids in d["ids"].items():
            np.save(f"{od}/ids_{sp}.npy", ids); inv[f"n_{sp}"] = int(len(ids)); inv[f"ids_{sp}_sha256"] = hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()
        np.save(f"{od}/ids_patch_train.npy", d["ids"]["train"][d["keep"][:len(d["ids"]["train"])]])
        inv["n_patch_train"] = int(d["keep"][:len(d["ids"]["train"])].sum()); inv["patches_per_image"] = NPI
        for sp in ["train", "val", "testc"]:
            for k in ["cls", "mp", "patch"]:
                f = f"{od}/{k}_{sp}.npy"
                if os.path.exists(f):
                    a = np.load(f, mmap_mode="r"); inv[f"{k}_{sp}_shape"] = list(a.shape)
                    inv[f"{k}_{sp}_nonfinite"] = int(sum((~np.isfinite(np.asarray(a[s:s + 512], np.float32))).sum() for s in range(0, a.shape[0], 512)))
        inv["bytes"] = sum(os.path.getsize(f) for f in glob.glob(f"{od}/*")); json.dump(inv, open(f"{od}/inventory.json", "w"), indent=1)
        print(f"part {p}:", {k: v for k, v in inv.items() if k.startswith("n_") or k.endswith("nonfinite") or k == "bytes"})
        assert all(v == 0 for k, v in inv.items() if k.endswith("nonfinite"))
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["output_GB"] = round(sum(os.path.getsize(f) for f in glob.glob(f"{WORK}/p*/*")) / 1e9, 3)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"], "output GB", RES["output_GB"])
