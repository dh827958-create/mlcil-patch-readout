WORKER = os.path.join(WORK, "worker_nb1.py")
NAME, KW = BACKBONES[BACKBONE]
if DRYRUN:  # tiny random models of the same family on CPU
    NAME, KW = {"dino": ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}), "dinov2s": ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}),
                "siglip2b": ("vit_tiny_patch16_224", {"img_size": IMG_SIZE, "class_token": False, "global_pool": "map"})}.get(
                BACKBONE, ("vit_tiny_patch16_224", {"img_size": IMG_SIZE}))

def run_workers(mode, files, tag, extra=None, ngpu=N_GPU):
    """Split files in contiguous halves, one worker per GPU. Raises if any worker fails."""
    parts = np.array_split(np.arange(len(files)), ngpu); procs = []; jobs = []
    for g, idx in enumerate(parts):
        if len(idx) == 0: continue
        fl = f"{WORK}/_files_{tag}_{g}.json"; json.dump([str(files[i]) for i in idx], open(fl, "w"))
        job = dict(mode=mode, model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, files=fl, ibot_url=globals().get("IBOT_URL"), fp32=BACKBONE in globals().get("FP32_BACKBONES", set()),
                   tag=f"{tag}:g{g}", out=f"{WORK}/_out_{tag}_{g}" + (".npz" if mode == "pcafit" else ".json"),
                   row0=int(idx[0]), **(extra or {}))
        jf = f"{WORK}/_job_{tag}_{g}.json"; json.dump(job, open(jf, "w")); jobs.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU_IDS[g]), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, WORKER, jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start()
        procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1)
    assert all(rc == 0 for rc in rcs), f"{tag}: worker return codes {rcs}"
    for j in jobs: RES["workers"][j["tag"]] = json.load(open(j["out"] + ".stats.json"))
    return jobs

with guard("selfcheck"):
    tf = META["train_files"][:16]
    j = run_workers("check", tf, "check", ngpu=1)[0]
    ck = json.load(open(j["out"])); RES["checks"]["selfcheck"] = ck
    # thresholds: fp16 must match fp32; GPU bicubic-antialias vs PIL bicubic differ slightly by design
    ck["pass"] = ck["fp16_vs_fp32_cls_cos_min"] > 0.995 and ck["gpu_vs_pil_preproc_cls_cos_min"] > 0.98
    print("selfcheck", ck)
    assert ck["pass"], "self-check failed"
assert "selfcheck" not in FAILED, "self-check failed: stop (no fallback)"
D, NP = ck["dim"], ck["n_patches"]

with guard("pca_fit"):
    rng = np.random.RandomState(SUBSET_SEED + 1)
    fit_idx = np.sort(rng.permutation(len(META["train_files"]))[:PCA_FIT_IMGS])
    jobs = run_workers("pcafit", META["train_files"][fit_idx], "pcafit")
    parts = [np.load(j["out"]) for j in jobs]
    n = sum(int(p["n"]) for p in parts); s = sum(p["s"] for p in parts); xtx = sum(p["xtx"] for p in parts)
    mu = s / n; C = xtx / n - np.outer(mu, mu)                     # covariance of patch tokens (fp64)
    ev, V = np.linalg.eigh(C); order = np.argsort(ev)[::-1]; ev, V = ev[order], V[:, order]
    W = V[:, :PCA_DIM]
    expl = float(ev[:PCA_DIM].sum() / ev.sum())
    np.savez(f"{OUT}/pca.npz", mu=mu.astype(np.float32), W=W.astype(np.float32), eigvals=ev, fit_rows=fit_idx, n_patches=n)
    RES["checks"]["pca"] = {"n_patches": n, "fit_images": len(fit_idx), "explained_var_ratio": expl,
                            "explained_at": {k: float(ev[:k].sum() / ev.sum()) for k in [32, 64, 128, 256] if k <= len(ev)}}
    print("PCA explained variance", RES["checks"]["pca"])
assert "pca_fit" not in FAILED, "PCA failed: stop"

with guard("disk_estimate"):
    need = sum(len(META[f"{sp}_files"]) * (2 * D + NP * PCA_DIM) * 2 for sp in ["train", "val"])
    free = shutil.disk_usage(WORK).free
    RES["checks"]["disk"] = {"need_GB": round(need / 1e9, 2), "free_GB": round(free / 1e9, 2), "n_patches": NP}
    print("disk estimate", RES["checks"]["disk"])
    assert need < free - 1e9, "patch features would not fit on /kaggle/working: stop (switch to streaming statistics)"
assert "disk_estimate" not in FAILED, "disk: stop"
for sp in ["train", "val"]:
    with guard(f"extract_{sp}"):
        N = len(META[f"{sp}_files"])
        mmp = {"cls": f"{OUT}/{sp}_cls.npy", "meanpatch": f"{OUT}/{sp}_meanpatch.npy", "patch": f"{OUT}/{sp}_patch_pca.npy"}
        shapes = {"cls": (N, D), "meanpatch": (N, D), "patch": (N, NP, PCA_DIM)}
        for k, f in mmp.items():
            a = np.lib.format.open_memmap(f, mode="w+", dtype=np.float16, shape=shapes[k]); a[:] = np.nan; a.flush(); del a
        run_workers("extract", META[f"{sp}_files"], f"ext_{sp}", extra={"pca": f"{OUT}/pca.npz", "mm": mmp})
        chk = {}
        for k, f in mmp.items():
            a = np.load(f, mmap_mode="r")
            nan_rows = int(np.isnan(a.reshape(N, -1)[:, :8].astype(np.float32)).any(1).sum())  # rows never written stay NaN
            chk[k] = {"shape": list(a.shape), "nan_rows": nan_rows, "GB": round(os.path.getsize(f) / 1e9, 3)}
        RES["checks"][f"extract_{sp}"] = chk; print(sp, chk)
        assert all(v["nan_rows"] == 0 for v in chk.values()), "unwritten / NaN rows"

for f in glob.glob(f"{WORK}/_*"): os.remove(f)
RES["output_GB"] = round(sum(os.path.getsize(f) for f in glob.glob(f"{OUT}/*")) / 1e9, 3)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED)
save_res()
print("\n==== SUMMARY", BACKBONE, RES["status"], "output GB", RES["output_GB"])
print(json.dumps({k: RES[k] for k in ["data", "checks", "timings", "workers", "notes"]}, indent=1, default=float)[:6000])
