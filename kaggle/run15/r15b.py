# RUN 15 B: DINOv2-L/14 with registers (frozen, fp16, 448x448 stretch: 1,024 patches of 1,024 dims), COCO 18k level of the DINOv2-B runs (parts {0, 1}
# of the full run), same holdout, test-C; no-refit protocol (Run 8 / Run 10): every head is fitted on the non-holdout rows, selected on the holdout.
#  Pass 1 (fitting rows): statistics of the raw tokens and of ReLU(p R) (R: seed 0, 1024 x 8192), CLS and mean patch (no patch stored).
#  Pass 2 (holdout + test-C): scores of L[V0 PCA-256] / L[V2 raw 1024] / L[V3 RP 8192] for every eps and k in {1, 3}, CLS and mean patch.
#  G = ridge on [CLS, mean patch] (lambda grid of Run 10), LP-G (grid of Run 10), S = z(G) + alpha z(L[V3]), S[LP] = z(LP-G) + alpha z(L[V3]).
#  The PCA-256 basis of V0 is the top-256 eigenvectors of the fitting-row patch covariance (DINOv2-B used the NB1 basis; no NB1 basis exists for ViT-L).
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("results_run10_{KIND}_", "results_run15b_").replace("r10_worker.py", "r15_worker.py"))
RES["run"] = "15B"; T15 = time.time(); cuda = dv.type == "cuda"; DM = 1024 if not DRYRUN else (384 if PATCH == 14 else 192); RES["model"] = MODEL; RES["timings"] = {}
rows = np.concatenate([SEG["a"], SEG["b"]]); hm = HOLD[rows]; Fr, Hr = rows[~hm], rows[hm]; YF, Yh = Ytr[Fr].astype(np.float32), Ytr[Hr].astype(np.uint8)
RES["n"] = {"images": int(len(rows)), "fit": int(len(Fr)), "hold": int(len(Hr)), "testc": int(len(TC))}; print(RES["n"], flush=True)
with guard("checkpoint"):   # name and sha256 of the timm checkpoint file actually used
    if not DRYRUN:
        import timm, hashlib as _h
        m_ = timm.create_model(MODEL, pretrained=True, num_classes=0); RES["checkpoint"] = {"timm_name": MODEL, "pretrained_cfg": {k: str(v) for k, v in m_.pretrained_cfg.items() if k in ("hf_hub_id", "url", "file", "tag", "architecture", "license")},
                                                                                      "n_params": int(sum(p.numel() for p in m_.parameters())), "num_prefix_tokens": int(m_.num_prefix_tokens), "embed_dim": int(m_.num_features)}
        fs_ = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/**/*.safetensors"), recursive=True) + glob.glob(os.path.expanduser("~/.cache/torch/hub/**/*.pth"), recursive=True))
        RES["checkpoint"]["files"] = {os.path.relpath(f, os.path.expanduser("~")): _h.sha256(open(f, "rb").read()).hexdigest() for f in fs_ if "large" in f or "vit_l" in f.lower() or len(fs_) == 1}
        del m_; print("checkpoint", RES["checkpoint"], flush=True); save10()
with guard("pass1"):
    t = time.time(); cut = np.array_split(np.arange(len(Fr)), NGPU); jobs = {}
    for g, c in enumerate(cut): np.save(f"{WORK}/_r15lab_{g}.npy", YF[c].astype(np.uint8)); jobs[g] = dict(mode="stats", files=fn_tr(Fr[c]), labels=f"{WORK}/_r15lab_{g}.npy", D=D3, seeds=[0])
    js, st = run_workers(jobs, "p1"); SUM = {}
    for j in js:
        z = np.load(j["out"] + ".npz")
        for k in z.files: SUM[k] = SUM.get(k, 0) + z[k].astype(np.float64)
    XF = np.concatenate([np.concatenate([np.load(f"{j['out']}_cls.npy"), np.load(f"{j['out']}_mp.npy")], 1) for j in js]).astype(np.float32)
    assert int(SUM["n"]) == len(Fr) and XF.shape == (len(Fr), 2 * DM); RES["pass1"] = {"seconds": round(time.time() - t, 1), "workers": st}; save10()
with guard("solve"):
    t = time.time(); nP = float(SUM["nP"]); cn = torch.tensor(SUM["cn"], device=dv).clamp(min=1); mu = torch.tensor(SUM["sp"], device=dv) / nP
    Sp = torch.tensor(SUM["spp"], device=dv) / nP - torch.outer(mu, mu); dif = torch.tensor(SUM["cps"], device=dv) / (NPI * cn)[:, None] - mu[None]
    ev, evec = torch.linalg.eigh(Sp); P0 = evec[:, -256:].flip(1); RES["pca_explained_256"] = float(ev[-256:].sum() / ev.sum())
    HD = {"pca0": lw(P0.T @ Sp @ P0, dif @ P0), "raw": lw(Sp, dif)}; RES["timings"]["solve_V0_V2"] = round(time.time() - t, 2)
    t = time.time(); mh = torch.tensor(SUM["sh0"], device=dv) / nP; Sh = torch.tensor(SUM["shh0"], device=dv) / nP - torch.outer(mh, mh)
    HD[f"rp{D3}s0"] = lw(Sh, torch.tensor(SUM["cph0"], device=dv) / (NPI * cn)[:, None] - mh[None]); del Sh; RES["timings"]["solve_V3"] = round(time.time() - t, 2)
    np.savez(f"{WORK}/_r15_heads.npz", **{f"W_{k}": W.float().cpu().numpy() for k, W in HD.items()}, mu_pca0=mu.float().cpu().numpy(), P_pca0=P0.float().cpu().numpy())
    del HD, Sp; gc.collect(); torch.cuda.empty_cache() if cuda else None; RES["accumulator_bytes_rp8192_fp64"] = int(sum(SUM[k].nbytes for k in ("sh0", "shh0", "cph0"))); save10()
VMAP = {"L[V0]": "pca0", "L[V2]": "raw", "L[V3-8192]": f"rp{D3}s0"}
with guard("pass2"):
    t = time.time(); files = fn_tr(Hr) + [fname("train2014", i) for i in TC]; nh = len(Hr); cut = np.array_split(np.arange(len(files)), NGPU)
    js, st = run_workers({g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r15_heads.npz", pre=list(VMAP.values()), ap=None) for g, c in enumerate(cut)}, "p2")
    SC2 = {(k, kk): np.concatenate([np.load(f"{j['out']}_{k}_k{kk}.npy") for j in js]) for k in VMAP.values() for kk in KS}
    X2 = np.concatenate([np.concatenate([np.load(f"{j['out']}_cls.npy"), np.load(f"{j['out']}_mp.npy")], 1) for j in js]).astype(np.float32); XH, XT = X2[:nh], X2[nh:]
    RES["pass2"] = {"seconds": round(time.time() - t, 1), "workers": st}; save10()
blk = lambda M, j: M[:, j * C:(j + 1) * C].astype(np.float64); NE = len(EPSG)
with guard("select"):
    t = time.time(); HS_, T_, SEL = {}, {}, {}
    for v, k in VMAP.items():
        cand = {(e, kk): mAP(blk(SC2[(k, kk)][:nh], i), Yh) for i, e in enumerate(EPSG) for kk in KS}; (e, kk) = max(cand, key=cand.get); i = EPSG.index(e)
        HS_[v] = blk(SC2[(k, kk)][:nh], i); T_[v] = blk(SC2[(k, kk)][nh:], i); SEL[v] = {"eps": e, "k": kk, "hold_mAP": cand[(e, kk)], "eps_at_grid_edge": e in (EPSG[0], EPSG[-1])}
    fg, sg = ridge_sel(XF, YF, XH, Yh, XF, YF, grid=R_LAM); fl, sl = lp(XF, YF, XH, Yh, XF, YF, "LP-G L"); RES["timings"]["G_LP"] = round(time.time() - t, 1)
    SEL["G"] = sg; SEL["LP-G"] = {k: v for k, v in sl.items() if k != "curves"}; RES["LP_curves"] = sl["curves"]; HS_["G"], HS_["LP-G"] = fg(XH), fl(XH); T_["G"], T_["LP-G"] = fg(XT), fl(XT)
    zL = zs(HS_["L[V3-8192]"])
    for nm, b in (("S", "G"), ("S[LP]", "LP-G")):
        zb = zs(HS_[b]); g_ = {x: mAP(zz(HS_[b], zb) + x * zz(HS_["L[V3-8192]"], zL), Yh) for x in A_GRID}; a_ = max(g_, key=g_.get); SEL[f"{nm}_alpha"] = a_
        T_[nm] = zz(T_[b], zb) + a_ * zz(T_["L[V3-8192]"], zL)
    RES["selected"] = SEL; save10()
with guard("report"):
    t = time.time(); RES["testc"] = {m: tab(s, EV["testc"]) for m, s in T_.items()}
    RES["ci"] = boot(T_, EV["testc"], [("L[V3-8192]", "LP-G"), ("L[V3-8192]", "L[V0]"), ("S[LP]", "LP-G")])
    for m, v in RES["testc"].items(): print(f"{m:12s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    E = RES["testc"]; d1 = E["L[V3-8192]"]["all"] - E["LP-G"]["all"]; d2 = E["L[V3-8192]"]["all"] - E["L[V0]"]["all"]; d3 = E["S[LP]"]["all"] - E["LP-G"]["all"]
    RES["predictions"] = {"B1": {"diff": d1, "pass": bool(d1 >= 3.0)}, "B2": {"diff": d2, "pass": bool(d2 >= 4.0)}, "B3": {"diff": d3, "pass": bool(d3 >= 3.0)}}
    for k, v in RES["predictions"].items(): print(k, v, "->", "ĐÚNG" if v["pass"] else "SAI", flush=True)
    np.savez_compressed(f"{WORK}/run15b_18k_dinov2l_testc_scores.npz", ids=TC, **{m: s.astype(np.float32) for m, s in T_.items()}); RES["timings"]["report"] = round(time.time() - t, 1)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["gpu_max_alloc_GB_main"] = max(torch.cuda.max_memory_allocated(d) for d in DEVS) / 1e9 if cuda else 0
RES["seconds_run15b"] = round(time.time() - T15, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"], RES["seconds_run15b"], "s")
