# GPU worker. family "cls": (1),(2),(2b),(3)   family "patch": (4),(5)
# usage: python worker_nb2.py job.json -> <out>_seed<s>.npz (holdout + val scores of the chosen configs) and <out>.json
# Patch tokens are streamed from the (memory-mapped) feature files in chunks, so 448 px features need not fit on the GPU.
import sys, json, time, numpy as np, torch
from lib_nb2 import Ridge, mAP
job = json.load(open(sys.argv[1])); cfg = job["cfg"]
dev = torch.device("cuda" if torch.cuda.is_available() and not job["dryrun"] else "cpu")
log = lambda *a: print(f"[{job['family']}]", *a, flush=True)
F = job["feats"]; M = np.load(f"{F}/meta.npz")
Ytr = torch.tensor(M["train_labels"], dtype=torch.float32, device=dev)
labels_tr = M["train_labels"]; N = len(Ytr); C = Ytr.shape[1]
OUT = {"selected": {}, "grid": {}, "checks": {}}; t0 = time.time()
HOLD = cfg["HOLDOUT_FRAC"]
def split(seed):
    p = np.random.RandomState(1000 + seed).permutation(N); nh = int(round(HOLD * N))
    return np.sort(p[nh:]), np.sort(p[:nh])

if job["family"] == "cls":
    X = torch.tensor(np.load(f"{F}/train_cls.npy"), dtype=torch.float32, device=dev)
    MP = torch.tensor(np.load(f"{F}/train_meanpatch.npy"), dtype=torch.float32, device=dev)
    Xv = torch.tensor(np.load(f"{F}/val_cls.npy"), dtype=torch.float32, device=dev)
    MPv = torch.tensor(np.load(f"{F}/val_meanpatch.npy"), dtype=torch.float32, device=dev)
    # raw features (no per-dim standardisation; centring inside Ridge). RP: R ~ N(0,1), H = ReLU(x R) as in RanPAC.
    variants = ["1_cls"] + [f"1_rp{m}" for m in cfg["RP_DIMS"]] + ["2_cls+meanpatch", "2b_meanpatch"] + (["3_cls_rp1536"] if cfg["RUN_M3"] else [])
    def feat(v, x, mp, seed):
        if v == "1_cls": return x
        if v == "2_cls+meanpatch": return torch.cat([x, mp], 1)          # 768 + 768 = 1536 dims
        if v == "2b_meanpatch": return mp                                # mean-patch head alone (for 8a)
        m = 1536 if v == "3_cls_rp1536" else int(v[4:])
        if (v, seed) not in RP:
            g = torch.Generator(device=dev).manual_seed(seed * 100003 + m)
            RP[(v, seed)] = torch.randn(x.shape[1], m, generator=g, device=dev)
        return torch.relu(x @ RP[(v, seed)])
    RP = {}
    for seed in cfg["SEEDS"]:
        fit, hold = split(seed); res = {"hold_idx": hold}
        for v in variants:
            Ft = feat(v, X, MP, seed); Fv = feat(v, Xv, MPv, seed)
            dt = torch.float64 if Ft.shape[1] <= 2048 else torch.float32     # fp32 eigh for 10000 dims (fp64 too slow on T4)
            rr = Ridge(Ft[fit], Ytr[fit], dt)
            g = {r: mAP(rr.predict(Ft[hold], rr.W(r)).cpu().numpy(), labels_tr[hold]) for r in cfg["R_LAM"]}
            rb = max(g, key=g.get); res[f"{v}|hold"] = rr.predict(Ft[hold], rr.W(rb)).cpu().numpy(); del rr
            rf = Ridge(Ft, Ytr, dt); Wf = rf.W(rb); res[f"{v}|val"] = rf.predict(Fv, Wf).cpu().numpy()   # refit on WHOLE train
            if cfg.get("SAVE_MODELS"):   # frozen model for later scoring of unseen images: score = (feat - mx) @ W + my
                res[f"{v}|model_W"] = Wf.cpu().numpy(); res[f"{v}|model_mx"] = rf.mx.cpu().numpy(); res[f"{v}|model_my"] = rf.my.cpu().numpy()
                if (v, seed) in RP: res[f"{v}|model_R"] = RP[(v, seed)].cpu().numpy()
            del rf
            OUT["selected"][f"{v}|{seed}"] = {"r_lam": rb, "hold_mAP": g[rb]}; OUT["grid"][f"{v}|{seed}"] = g
            log(f"seed {seed} {v}: dim {Ft.shape[1]} r={rb} hold mAP {g[rb]:.2f}  ({time.time() - t0:.0f}s)")
            del Ft, Fv
            if dev.type == "cuda": torch.cuda.empty_cache()
        np.savez(f"{job['out']}_seed{seed}.npz", **res)
else:
    Pm = np.load(f"{F}/train_patch_pca.npy", mmap_mode="r"); Pvm = np.load(f"{F}/val_patch_pca.npy", mmap_mode="r")
    _, NP_, D = Pm.shape; KMAX = max(cfg["TOPK"]); BCH = max(8, int(2 ** 28 // (NP_ * D * 4)))   # ~256 MB per chunk
    def stream(mm, idx=None):
        n = mm.shape[0] if idx is None else len(idx)
        for a in range(0, n, BCH):
            arr = mm[a:a + BCH] if idx is None else mm[idx[a:a + BCH]]
            yield a, torch.from_numpy(np.ascontiguousarray(arr)).to(dev).float()
    def gram(mm, idx=None):
        G = torch.zeros(D, D, dtype=torch.float64, device=dev); ps = torch.zeros(mm.shape[0] if idx is None else len(idx), D, dtype=torch.float64, device=dev)
        for a, x in stream(mm, idx):
            ps[a:a + len(x)] = x.sum(1).double(); xx = x.reshape(-1, D); G += (xx.T @ xx).double()
        return G, ps
    def score_pass(mm, idx, Ws):
        """one pass over the images; Ws: name -> (W, bias, d). Returns name -> {k: top-k mean, 'mean': mean over patches}."""
        out = {n: {k: [] for k in cfg["TOPK"] + ["mean"]} for n in Ws}
        for a, x in stream(mm, idx):
            for n, (W, b, d) in Ws.items():
                s = x[:, :, :d] @ W + b; top = s.topk(KMAX, dim=1).values
                for k in cfg["TOPK"]: out[n][k].append(top[:, :k].mean(1).cpu())
                out[n]["mean"].append(s.mean(1).cpu())
        return {n: {k: torch.cat(v).numpy() for k, v in o.items()} for n, o in out.items()}
    def readouts(G, ps, Y, n_img, d, r):
        """(4) positive-only: w_c = (S_T + eps I)^-1 (mu_c+ - mu);  (5) centred patch ridge, image label on every patch."""
        nP = n_img * NP_; mu = ps.sum(0) / nP; S = G / nP - torch.outer(mu, mu)
        S, mu, ps = S[:d, :d], mu[:d], ps[:, :d]; I = torch.eye(d, dtype=S.dtype, device=dev)
        Yd = Y.double(); nc = Yd.sum(0)
        muc = (Yd.T @ ps) / (NP_ * nc.clamp(min=1))[:, None]                    # mean patch of images with class c
        W4 = torch.linalg.solve(S + r * torch.trace(S) / d * I, (muc - mu).T)
        G5 = nP * S; XtY = (ps - NP_ * mu).T @ (Yd - Yd.mean(0))
        W5 = torch.linalg.solve(G5 + r * torch.trace(G5) / d * I, XtY); b5 = (Yd.mean(0) - mu @ W5)
        return {"4_pos": (W4.float(), torch.zeros(C, device=dev)), "5_ridge": (W5.float(), b5.float())}
    METH = ["4_pos"] + (["5_ridge"] if cfg["RUN_M5"] else [])
    Gtot, psum = gram(Pm); log(f"train Gram done ({time.time() - t0:.0f}s), chunk {BCH}, patches/img {NP_}")
    eq = []
    for seed in cfg["SEEDS"]:
        fit, hold = split(seed); res = {"hold_idx": hold}
        Gh, _ = gram(Pm, hold); Gf = Gtot - Gh; psf = psum[torch.as_tensor(fit, device=dev)]
        Ws, R = {}, {}
        for d in cfg["PATCH_DIMS"]:
            for r in cfg["R_EPS"]:
                R[(d, r)] = readouts(Gf, psf, Ytr[fit], len(fit), d, r)
                for m in METH: Ws[(m, d, r)] = (*R[(d, r)][m], d)
                if cfg["RUN_M5"]: eq.append(float(torch.nn.functional.cosine_similarity(R[(d, r)]["4_pos"][0], R[(d, r)]["5_ridge"][0], dim=0).min()))
        SH = score_pass(Pm, hold, Ws)                                              # every (method, dim, eps, k) in one pass
        chosen = {}
        for d in cfg["PATCH_DIMS"]:
            for m in METH:
                for pool in ["topk", "mean"]:
                    ks = cfg["TOPK"] if pool == "topk" else ["mean"]
                    cand = {(r, k): mAP(SH[(m, d, r)][k], labels_tr[hold]) for r in cfg["R_EPS"] for k in ks}
                    rb, kb = max(cand, key=cand.get); name = f"{m}_{pool}|d{d}"
                    res[f"{name}|hold"] = SH[(m, d, rb)][kb]; chosen[name] = (m, d, rb, kb)
                    OUT["selected"][f"{name}|{seed}"] = {"r": rb, "k": kb, "hold_mAP": cand[(rb, kb)]}
                    OUT["grid"][f"{name}|{seed}"] = {f"{a}|{b}": v for (a, b), v in cand.items()}
                    log(f"seed {seed} {name}: eps={rb} k={kb} hold mAP {cand[(rb, kb)]:.2f} ({time.time() - t0:.0f}s)")
        # refit on the WHOLE train set with the chosen (eps), score val in one pass
        Wv = {}
        for name, (m, d, rb, kb) in chosen.items():
            Wv[name] = (*readouts(Gtot, psum, Ytr, N, d, rb)[m], d)
        SV = score_pass(Pvm, None, Wv)
        for name, (m, d, rb, kb) in chosen.items():
            res[f"{name}|val"] = SV[name][kb]
            if cfg.get("SAVE_MODELS"):   # frozen patch head: image score = mean of top-k of (p[:d] @ W + b)
                W, b, _ = Wv[name]; res[f"{name}|model_W"] = W.cpu().numpy(); res[f"{name}|model_b"] = b.cpu().numpy()
                res[f"{name}|model_k"] = np.array(kb if kb != "mean" else -1); res[f"{name}|model_d"] = np.array(d)
        np.savez(f"{job['out']}_seed{seed}.npz", **res)
    if eq: OUT["checks"]["w4_vs_w5_min_cosine"] = min(eq)
OUT["seconds"] = round(time.time() - t0, 1)
json.dump(OUT, open(f"{job['out']}.json", "w"), default=str); log("done", OUT["seconds"], "s", OUT["checks"])
