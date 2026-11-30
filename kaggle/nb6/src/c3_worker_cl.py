# Continual worker: one protocol on one GPU. usage: python worker_cl.py job.json
# Statistics only (no image is stored or revisited):
#   G (ridge on [CLS, mean patch]): n, sum f, sum f f^T, and per G-variant sum y, sum f y^T (centred ridge solved from sums)
#   L (positive-only patch readout): number of patches, sum p, sum p p^T over ALL patches of every task image (global),
#     and per class the patch sum of its positive images, accumulated only at the task that introduces the class.
# Two passes per task (as NB4): pass 1 = previous stats + 80% of the task -> z statistics and b on the 20% holdout;
# pass 2 = add the holdout -> final models of the task, scored on the old val.
import sys, json, time, numpy as np, torch
from lib_nb2 import mAP
job = json.load(open(sys.argv[1])); cfg = job["cfg"]
dev = torch.device("cuda" if torch.cuda.is_available() and not job["dryrun"] else "cpu")
log = lambda *a: print(f"[{job['protocol']}{'|' + job['tag'] if job.get('tag') else ''}]", *a, flush=True)
F = job["feats"]; M = np.load(f"{F}/meta.npz"); t0 = time.time()
Y = M["train_labels"].astype(np.float64); N, C = Y.shape
Ftr = torch.tensor(np.concatenate([np.load(f"{F}/train_cls.npy"), np.load(f"{F}/train_meanpatch.npy")], 1), dtype=torch.float64, device=dev)
Fv = torch.tensor(np.concatenate([np.load(f"{F}/val_cls.npy"), np.load(f"{F}/val_meanpatch.npy")], 1), dtype=torch.float64, device=dev)
Pm = np.load(f"{F}/train_patch_pca.npy", mmap_mode="r"); _, NP_, D = Pm.shape
DF = Ftr.shape[1]; KMAX = max(cfg["TOPK"]); BCH = max(8, int(2 ** 27 // (NP_ * D * 4)))
# per-image patch Gram (CPU, fp32) and patch sums: task statistics are then sums over task images
GI = torch.zeros(N, D, D, dtype=torch.float32); PS = torch.zeros(N, D, dtype=torch.float64)
for a in range(0, N, BCH):
    x = torch.from_numpy(np.ascontiguousarray(Pm[a:a + BCH])).to(dev).float()
    GI[a:a + len(x)] = torch.bmm(x.transpose(1, 2), x).cpu(); PS[a:a + len(x)] = x.sum(1).double().cpu()
Pv = torch.from_numpy(np.ascontiguousarray(np.load(f"{F}/val_patch_pca.npy", mmap_mode="r")[:])).to(dev)   # old val patches (fp16) on GPU
log(f"per-image Gram + val patches ready ({time.time() - t0:.0f}s), N={N}, patches/img={NP_}, D={D}")

def pooled(P, W, ks):
    """image scores for several k at once: mean of top-k of patch scores p @ W (W: D x C)."""
    out = {k: [] for k in ks}
    for a in range(0, P.shape[0], 256):
        x = P[a:a + 256].to(dev).float() if P.device != dev or P.dtype != torch.float32 else P[a:a + 256]
        top = (x @ W).topk(max(ks), dim=1).values
        for k in ks: out[k].append(top[:, :k].mean(1))
    return {k: torch.cat(v).cpu().numpy() for k, v in out.items()}
def train_patches(idx):
    return torch.from_numpy(np.ascontiguousarray(Pm[np.sort(idx)])).to(dev), np.sort(idx)

WAC = cfg.get("WAC", False); WBUF = 8192
class Wac:
    """W = (X^T Omega X + gamma I)^-1 X^T Omega Y, accumulated over tasks; omega_i = mean_k v_k over the image's positive
    training labels (incl. pseudo labels for -pl), v_k = 1/sqrt(f_k), f_k = cumulative positive count of class k (this variant's
    training targets, counted per image occurrence up to and including the current task). Optional random buffer: ReLU(x R), R ~ N(0,1)."""
    def __init__(s, buf, seed):
        s.buf = buf; d = WBUF if buf else DF
        if buf:
            g = torch.Generator(device=dev).manual_seed(777 + seed); s.R = torch.randn(DF, WBUF, generator=g, device=dev, dtype=torch.float64)
        s.xx = torch.zeros(d, d, dtype=torch.float64, device=dev); s.xy = torch.zeros(d, C, dtype=torch.float64, device=dev); s.f = np.zeros(C)
    def feat(s, F_): return torch.relu(F_ @ s.R) if s.buf else F_
    def add(s, idx, yv, omega):
        x = s.feat(Ftr[torch.as_tensor(idx, device=dev)]); w = torch.tensor(omega, dtype=torch.float64, device=dev)[:, None]
        s.xx += x.T @ (w * x); s.xy += x.T @ (w * torch.tensor(yv, dtype=torch.float64, device=dev))
    def copy(s):
        o = Wac.__new__(Wac); o.buf = s.buf; o.f = s.f.copy(); o.xx = s.xx.clone(); o.xy = s.xy.clone()
        if s.buf: o.R = s.R
        return o
    def model(s, gamma_mode, r):
        d = s.xx.shape[0]; gam = 1000.0 if gamma_mode == "g1000" else r * float(torch.trace(s.xx)) / d
        W = torch.linalg.solve(s.xx + gam * torch.eye(d, dtype=s.xx.dtype, device=dev), s.xy)
        return lambda F_: (s.feat(F_) @ W).cpu().numpy(), W
def omega_of(yv, f):
    v = 1 / np.sqrt(np.maximum(f, 1)); pos = yv > 0
    return (pos * v[None]).sum(1) / np.maximum(pos.sum(1), 1)
class Stats:
    def __init__(s, gvars):
        s.n = 0; s.sf = torch.zeros(DF, dtype=torch.float64, device=dev); s.sff = torch.zeros(DF, DF, dtype=torch.float64, device=dev)
        s.sy = {v: torch.zeros(C, dtype=torch.float64, device=dev) for v in gvars}; s.sfy = {v: torch.zeros(DF, C, dtype=torch.float64, device=dev) for v in gvars}
        s.nP = 0; s.sp = torch.zeros(D, dtype=torch.float64); s.spp = torch.zeros(D, D, dtype=torch.float64)
        s.cps = torch.zeros(C, D, dtype=torch.float64); s.cn = torch.zeros(C, dtype=torch.float64)
    def copy(s):
        o = Stats([]); o.n, o.nP = s.n, s.nP
        for k in ["sf", "sff", "sp", "spp", "cps", "cn"]: setattr(o, k, getattr(s, k).clone())
        o.sy = {v: t.clone() for v, t in s.sy.items()}; o.sfy = {v: t.clone() for v, t in s.sfy.items()}; return o
    def add(s, idx, ylab, pos_classes):
        """idx: images of this task part; ylab: {gvar: (len(idx) x C) targets}; pos_classes: classes whose positive patch sums are added."""
        ii = torch.as_tensor(idx, device=dev); f = Ftr[ii]
        s.n += len(idx); s.sf += f.sum(0); s.sff += f.T @ f
        for v, yv in ylab.items():
            if v not in s.sy: continue
            yt = torch.tensor(yv, dtype=torch.float64, device=dev); s.sy[v] += yt.sum(0); s.sfy[v] += f.T @ yt
        s.nP += len(idx) * NP_; s.sp += PS[idx].sum(0)
        for a in range(0, len(idx), 1000): s.spp += GI[idx[a:a + 1000]].sum(0).double()
        yc = torch.tensor(Y[idx][:, pos_classes], dtype=torch.float64)          # true labels of the task's own classes
        s.cps[pos_classes] += yc.T @ PS[idx]; s.cn[pos_classes] += yc.sum(0)
    def merge(s, o):
        s.n += o.n; s.nP += o.nP
        for k in ["sf", "sff", "sp", "spp", "cps", "cn"]: setattr(s, k, getattr(s, k) + getattr(o, k))
        for v in s.sy: s.sy[v] = s.sy[v] + o.sy[v]; s.sfy[v] = s.sfy[v] + o.sfy[v]
        return s
    def G(s, v, r):
        mu = s.sf / s.n; Gc = s.sff - s.n * torch.outer(mu, mu); yb = s.sy[v] / s.n; XtY = s.sfy[v] - s.n * torch.outer(mu, yb)
        W = torch.linalg.solve(Gc + r * torch.trace(Gc) / DF * torch.eye(DF, dtype=Gc.dtype, device=dev), XtY)
        return lambda f: ((f - mu) @ W + yb).cpu().numpy()
    def L(s, r, classes):
        mu = s.sp / s.nP; S = s.spp / s.nP - torch.outer(mu, mu); W = torch.zeros(D, C, dtype=torch.float64)
        muc = s.cps[classes] / (NP_ * s.cn[classes].clamp(min=1))[:, None]
        W[:, classes] = torch.linalg.solve(S + r * torch.trace(S) / D * torch.eye(D, dtype=S.dtype), (muc - mu).T)
        return W.float().to(dev)

def f1_threshold(s, y):
    """threshold with the best F1 for one class (s: ridge output, y: 0/1), over PL_GRID."""
    best, bt = -1, cfg["PL_GRID"][0]
    for t in cfg["PL_GRID"]:
        p = s > t; tp = (p & y).sum(); f1 = 2 * tp / max(p.sum() + y.sum(), 1)
        if f1 > best: best, bt = f1, t
    return bt
def run(tasks, seed, prm, oracle=False, order_tag="", nb4_split=False):
    """one seed, one task order. oracle=True: every task image carries ALL 80 labels (reference B; with tasks=[all classes]
    and nb4_split=True it is the one-shot reference A, using NB4's exact 80/20 split)."""
    GV = ["naive", "pl0.7", "plT"] if not oracle else ["oracle"]
    WV = [f"wac{'_pl' if pl else ''}{'_buf' if bf else ''}|{gm}" for pl in [False, True] for bf in [False, True] for gm in ["g1000", "grel"]] if (WAC and not oracle and order_tag == "") else []
    wst = {v: Wac("_buf" in v, seed) for v in WV}
    st = Stats(GV); learned = []; out = {"tasks": []}; prevG = {}; thrT = np.full(C, np.nan)
    rs = np.random.RandomState(5000 + seed)
    for t, cls in enumerate(tasks):
        tidx = np.where(Y[:, cls].any(1))[0]                                    # KRT: image in task if it has any label of the task
        nh = int(round(cfg["HOLDOUT_FRAC"] * len(tidx)))
        if nb4_split:
            p = np.random.RandomState(1000 + seed).permutation(N); hold, fit = np.sort(p[:nh]), np.sort(p[nh:])
        else:
            perm = rs.permutation(len(tidx)); hold, fit = np.sort(tidx[perm[:nh]]), np.sort(tidx[perm[nh:]])
        old = list(learned); learned = learned + list(cls)
        def targets(idx):
            ylab = {}
            base = np.zeros((len(idx), C)); base[:, cls] = Y[idx][:, cls]       # only the task's own labels
            for v in GV:
                yv = base.copy()
                if v == "oracle": yv = Y[idx].copy()                              # all 80 labels
                elif v.startswith("pl") and old:                                 # L3A-style pseudo labels for old classes (G only)
                    thr = thrT[old] if v == "plT" else float(v[2:]); pr = prevG[v](Ftr[torch.as_tensor(idx, device=dev)])
                    yv[:, old] = np.maximum(yv[:, old], (pr[:, old] > thr).astype(np.float64))
                ylab[v] = yv
            for v in WV:                                                         # WAC targets (+ pseudo labels 0.7 for -pl)
                yv = base.copy()
                if "_pl" in v and old:
                    pr = prevG[v](Ftr[torch.as_tensor(idx, device=dev)]); yv[:, old] = np.maximum(yv[:, old], (pr[:, old] > 0.7).astype(np.float64))
                ylab[v] = yv
            return ylab
        pos_cls = list(range(C)) if oracle else list(cls)
        # ---- pass 1: previous tasks + 80% of this task -> holdout statistics ----
        yfit, yhold = targets(fit), targets(hold)
        dfit = Stats(GV); dfit.add(fit, yfit, pos_cls); dhold = Stats(GV); dhold.add(hold, yhold, pos_cls)
        s1 = st.copy().merge(dfit)
        w1 = {}
        for v in WV:                                                             # cumulative class frequencies incl. this task
            wst[v].f = wst[v].f + yfit[v].sum(0) + yhold[v].sum(0)
            w1[v] = wst[v].copy(); w1[v].add(fit, yfit[v], omega_of(yfit[v], wst[v].f))
        Ph, hs = train_patches(hold)
        hz = {}
        for v in GV: hz[v] = s1.G(v, prm["G_lam"])(Ftr[torch.as_tensor(hs, device=dev)])
        for v in WV: hz[v] = w1[v].model(v.split("|")[1], prm["G_lam"])[0](Ftr[torch.as_tensor(hs, device=dev)])
        hzL = pooled(Ph, s1.L(prm["L_eps"], learned), [prm["L_k"]])[prm["L_k"]]
        if "plT" in GV:                                                          # per-class F1 threshold, once, at the intro task
            for c in cls: thrT[c] = f1_threshold(hz["plT"][:, c], Y[hs][:, c].astype(bool))
        zst = {v: (hz[v].mean(0), hz[v].std(0) + 1e-8) for v in GV}; zst["L"] = (hzL.mean(0), hzL.std(0) + 1e-8)   # label-free
        # b chosen on the holdout with the labels of THIS task's classes only
        yh = Y[hs][:, cls]; bsel = {}
        for v in GV + WV: zst[v] = (hz[v].mean(0), hz[v].std(0) + 1e-8)
        for v in GV + WV:
            zg = (hz[v] - zst[v][0]) / zst[v][1]; zl = (hzL - zst["L"][0]) / zst["L"][1]
            g = {b: mAP(np.maximum(zg[:, cls], zl[:, cls] + b), yh) for b in cfg["B_GRID"]}; bsel[v] = max(g, key=g.get)
        # ---- pass 2: add the holdout -> final models of task t ----
        st.merge(dfit).merge(dhold); del dfit, dhold
        for v in GV: prevG[v] = st.G(v, prm["G_lam"])
        WW = {}
        for v in WV:
            wst[v].add(fit, yfit[v], omega_of(yfit[v], wst[v].f)); wst[v].add(hold, yhold[v], omega_of(yhold[v], wst[v].f))
            prevG[v], WW[v] = wst[v].model(v.split("|")[1], prm["G_lam"])
        del w1
        WL = st.L(prm["L_eps"], learned)
        # size of the two-stage approximation: z statistics of the FINAL models on the same holdout vs those used (pass 1)
        fz = {v: prevG[v](Ftr[torch.as_tensor(hs, device=dev)]) for v in GV + WV}; fz["L"] = pooled(Ph, WL, [prm["L_k"]])[prm["L_k"]]; del Ph
        zd = {}
        for k_, a_ in fz.items():
            m0, s0 = zst[k_]; m1, s1_ = a_.mean(0), a_.std(0) + 1e-8; cl = learned
            zd[k_] = {"mean_shift_in_sd": float(np.mean(np.abs(m1[cl] - m0[cl]) / s0[cl])), "sd_ratio_minus1": float(np.mean(np.abs(s1_[cl] / s0[cl] - 1)))}
        rec = {"zdrift": zd, "t": t, "classes": cls, "n_task": int(len(tidx)), "n_hold": int(nh), "zstats": {k: [a.tolist(), b.tolist()] for k, (a, b) in zst.items()},
               "b": bsel, "val": {v: prevG[v](Fv).astype(np.float16) for v in GV + WV}}
        rec["val"]["L"] = pooled(Pv, WL, [prm["L_k"]])[prm["L_k"]].astype(np.float16)
        out["tasks"].append(rec)
        log(f"{order_tag} seed {seed} task {t}: {len(cls)} classes, {len(tidx)} imgs (hold {nh}), b={bsel} ({time.time() - t0:.0f}s)")
    out["final_WL"] = WL.cpu().numpy(); out["final_G"] = {}; out["thr_tuned"] = thrT.tolist()
    out["check500"] = {v: prevG[v](Fv[:500]).astype(np.float32) for v in GV + WV}
    out["final_WAC"] = {v: {"W": WW[v].cpu().numpy().astype(np.float32)} for v in WV}   # buffer R: same for all variants of a seed
    if WV: out["wac_R"] = Wac(True, seed).R.float().cpu().numpy()
    out["check500"]["L"] = pooled(Pv[:500], WL, [prm["L_k"]])[prm["L_k"]].astype(np.float32)
    for v in GV:   # final G weights for the unused-val scoring
        mu = st.sf / st.n; Gc = st.sff - st.n * torch.outer(mu, mu); yb = st.sy[v] / st.n; XtY = st.sfy[v] - st.n * torch.outer(mu, yb)
        W = torch.linalg.solve(Gc + prm["G_lam"] * torch.trace(Gc) / DF * torch.eye(DF, dtype=Gc.dtype, device=dev), XtY)
        out["final_G"][v] = {"W": W.cpu().numpy(), "mu": mu.cpu().numpy(), "yb": yb.cpu().numpy()}
    return out

import pickle
tasks = cfg["PROTOCOLS"][job["protocol"]]
for seed in cfg["SEEDS"]:
    prm = job["params"][str(seed)]
    res = {"main": run(tasks, seed, prm)}
    res["oracle"] = run(tasks, seed, prm, oracle=True, order_tag="oracle B")                       # reference B
    if job.get("oneshot"): res["oneshot"] = run([list(range(C))], seed, prm, oracle=True, order_tag="one-shot A", nb4_split=True)   # reference A
    if seed == cfg["SEEDS"][0] and not job.get("no_reverse"):      # order-invariance check of L-cl: reversed task order -> final L weights must match
        rv = run(tasks[::-1], seed, prm, order_tag="reversed")
        a, b = res["main"]["final_WL"], rv["final_WL"]; res["order_check_rel_err"] = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-12))
        log("order invariance of L-cl: max rel. error", res["order_check_rel_err"])
    pickle.dump(res, open(f"{job['out']}_seed{seed}.pkl", "wb"))
log("done", round(time.time() - t0, 1), "s")
