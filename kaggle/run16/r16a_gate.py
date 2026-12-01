"""RUN 16 A (CPU): per-image gating of S = z_first + alpha * z_patch, from the rebuilt holdout / test-C scores (kaggle/run16/out/*/run16_<level>_<bk>_scores.npz).
Settings (10): COCO 9k, 18k x {DINOv2-B, DINOv3-B} x first branch {LP-G, AP} (RUN 10) and 72k x {DINOv2-B, DINOv3-B} x LP-G (RUN 9); patch branch L[RP 8192].
z statistics per class from the holdout scores of each branch. S: alpha on the holdout (A_GRID of the earlier runs). Signals per image (scores only):
 g1 = #classes with z_patch > tau, g2 = #classes with z_first > tau, g3 = top1 - top2 of z_first, g4 = entropy of softmax(z_patch).
 R1: alpha = alpha_lo if the signal says "few objects" (g1, g2, g4 <= theta; g3 >= theta) else alpha_hi.  R2 (g1, g2): alpha = alpha_hi * min(1, g / g0).
 Oracle (diagnostic): R1 with the true class count (1 vs >= 2). Grids: alpha in {0, 0.25, 0.5, 1, 2, 3, 5}; tau in TAUS; theta: integers 0..5 (g1, g2),
 holdout deciles (g3, g4); g0 in {1, 2, 3, 4, 5, 6, 8}. Every choice on the holdout. Best common rule: highest mean holdout mAP over the 10 settings.
usage: python r16a_gate.py <repo root> <out json> [settings filter]"""
import sys, os, json, itertools, numpy as np, torch
root, out = sys.argv[1:3]; FLT = sys.argv[3] if len(sys.argv) > 3 else None; torch.set_num_threads(int(os.environ.get("NT", os.cpu_count())))
L_ = dict(np.load(f"{root}/data/full_coco_lists.npz")); C = 80; Ylab = np.unpackbits(L_["train_labels_packed"], axis=1)[:, :C].astype(bool); row = {int(i): r for r, i in enumerate(L_["train_ids"])}
lab = lambda ids: Ylab[[row[int(i)] for i in ids]]
AG = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]; SG = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]; TAUS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]; G0S = [1, 2, 3, 4, 5, 6, 8]; NB = int(os.environ.get("NB", 1000))
def mapf(S, Y):
    """mAP (%) of score matrix S (n x C) vs bool labels Y (classes without positives / negatives dropped), torch, exact ties as stable sort."""
    s = torch.as_tensor(S, dtype=torch.float32); y = torch.as_tensor(Y); o = torch.argsort(-s, dim=0, stable=True); yo = torch.gather(y, 0, o).double()
    npos = yo.sum(0); prec = yo.cumsum(0) / torch.arange(1, len(yo) + 1, dtype=torch.float64)[:, None]; ap = (prec * yo).sum(0) / npos.clamp(min=1)
    ok = (npos > 0) & (npos < len(yo)); return float(ap[ok].mean() * 100)
def zs(h): return h.mean(0), h.std(0) + 1e-8
def signals(zf, zl, tau):
    p = np.exp(zl - zl.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); srt = np.sort(zf, 1)
    return {"g1": (zl > tau).sum(1).astype(float), "g2": (zf > tau).sum(1).astype(float), "g3": srt[:, -1] - srt[:, -2], "g4": -(p * np.log(p + 1e-30)).sum(1)}
def comb(zf, zl, a): return zf + (a[:, None] if np.ndim(a) else a) * zl
def fit_rules(hf, hl, Yh, ncls_h):
    """all rules on the holdout -> {rule: (holdout mAP, params)}; S included."""
    R = {}; gS = {a: mapf(comb(hf, hl, a), Yh) for a in SG}; aS = max(gS, key=gS.get); R["S"] = (gS[aS], {"alpha": aS, "at_edge": aS in (SG[0], SG[-1])})
    for sig in ("g1", "g2", "g3", "g4"):
        best = (-1, None)
        for tau in (TAUS if sig in ("g1", "g2") else [None]):
            g = signals(hf, hl, tau if tau is not None else 0.0)[sig]
            ths = range(0, 6) if sig in ("g1", "g2") else sorted(set(np.round(np.percentile(g, np.arange(10, 100, 10)), 6)))
            for th in ths:
                few = (g >= th) if sig == "g3" else (g <= th)
                for alo, ahi in itertools.product(AG, AG):
                    m = mapf(comb(hf, hl, np.where(few, alo, ahi)), Yh)
                    if m > best[0]: best = (m, {"tau": tau, "theta": float(th), "alpha_lo": alo, "alpha_hi": ahi})
        p = best[1]; p["at_edge"] = {"alpha_lo": p["alpha_lo"] in (AG[0], AG[-1]), "alpha_hi": p["alpha_hi"] in (AG[0], AG[-1]), "tau": p["tau"] in (TAUS[0], TAUS[-1]) if p["tau"] is not None else False}; R[f"R1-{sig}"] = best
    for sig in ("g1", "g2"):
        best = (-1, None)
        for tau in TAUS:
            g = signals(hf, hl, tau)[sig]
            for g0, ahi in itertools.product(G0S, AG):
                m = mapf(comb(hf, hl, ahi * np.minimum(1.0, g / g0)), Yh)
                if m > best[0]: best = (m, {"tau": tau, "g0": g0, "alpha_hi": ahi})
        p = best[1]; p["at_edge"] = {"g0": p["g0"] in (G0S[0], G0S[-1]), "alpha_hi": p["alpha_hi"] in (AG[0], AG[-1]), "tau": p["tau"] in (TAUS[0], TAUS[-1])}; R[f"R2-{sig}"] = best
    best = (-1, None)
    for alo, ahi in itertools.product(AG, AG):
        m = mapf(comb(hf, hl, np.where(ncls_h == 1, alo, ahi)), Yh)
        if m > best[0]: best = (m, {"alpha_lo": alo, "alpha_hi": ahi})
    best[1]["at_edge"] = {k: best[1][k] in (AG[0], AG[-1]) for k in ("alpha_lo", "alpha_hi")}; R["oracle"] = best; return R
def apply_rule(name, p, zf, zl, ncls):
    if name == "S": return comb(zf, zl, p["alpha"])
    if name == "oracle": return comb(zf, zl, np.where(ncls == 1, p["alpha_lo"], p["alpha_hi"]))
    kind, sig = name.split("-"); g = signals(zf, zl, p["tau"] if p.get("tau") is not None else 0.0)[sig]
    if kind == "R1": few = (g >= p["theta"]) if sig == "g3" else (g <= p["theta"]); return comb(zf, zl, np.where(few, p["alpha_lo"], p["alpha_hi"]))
    return comb(zf, zl, p["alpha_hi"] * np.minimum(1.0, g / p["g0"]))
# ---- test-C groups and weighted bootstrap (conventions of r10_count.py) ----
TC = L_["testC_ids"]; YT = lab(TC); nT = YT.sum(1); GRP = {"1": nT == 1, "2": nT == 2, "3-4": (nT >= 3) & (nT <= 4), "5+": nT >= 5, "all": np.ones(len(TC), bool)}
MASK = {g: (~YT) | (YT & m[:, None]) for g, m in GRP.items()}; Yt = torch.tensor(YT); N = len(YT)
def prep(S):
    o = torch.argsort(-torch.tensor(S, dtype=torch.float32), dim=0, stable=True); return o, torch.gather(Yt, 0, o).double(), {g: torch.gather(torch.tensor(M), 0, o).double() for g, M in MASK.items()}
def apw(w, P, g):
    o, yo, vo = P; ww = w[o] * vo[g]; wy = ww * yo; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
    for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
    npos = wy.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == ww.sum(0))] = float("nan"); return float(torch.nanmean(a)) * 100
SETTINGS = [(lv, bk, fb) for lv in ("9k", "18k") for bk in ("dino", "dinov3b") for fb in ("LP-G", "AP")] + [("72k", bk, "LP-G") for bk in ("dino", "dinov3b")]
RES = json.load(open(out)) if os.path.exists(out) else {"settings": {}}
for lv, bk, fb in SETTINGS:
    key = f"{lv}|{bk}|{fb}"
    if (FLT and FLT not in key) or key in RES["settings"]: continue
    z = np.load(f"{root}/kaggle/run16/out/mlcil-run16h-{bk}/run16_{lv}_{bk}_scores.npz"); assert (z["testc_ids"] == TC).all()
    Yh = lab(z["hold_ids"]); nh = Yh.sum(1); HF, HL = z[f"hold_{fb}"].astype(np.float64), z["hold_L"].astype(np.float64); TF, TL = z[f"testc_{fb}"].astype(np.float64), z["testc_L"].astype(np.float64)
    sF, sL = zs(HF), zs(HL); hf, hl, tf, tl = (HF - sF[0]) / sF[1], (HL - sL[0]) / sL[1], (TF - sF[0]) / sF[1], (TL - sL[0]) / sL[1]
    R = fit_rules(hf, hl, Yh, nh); T = {"first": TF}; T.update({nm: apply_rule(nm, p, tf, tl, nT) for nm, (m, p) in R.items()})
    P_ = {m: prep(s) for m, s in T.items()}; one = torch.ones(N, dtype=torch.float64); tab = {m: {g: apw(one, P_[m], g) for g in GRP} for m in T}
    rules = [m for m in T if m not in ("first", "S")]; pairs = [(r, b) for r in rules for b in ("S", "first")]; bs = {p: {g: np.zeros(NB) for g in ("1", "all")} for p in pairs}; gen = np.random.RandomState(0)
    for b in range(NB):
        w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64); cc = {(m, g): apw(w, P_[m], g) for m in T for g in ("1", "all")}
        for a_, b_ in pairs:
            for g in ("1", "all"): bs[(a_, b_)][g][b] = cc[(a_, g)] - cc[(b_, g)]
    RES["settings"][key] = {"n_hold": int(len(Yh)), "hold_mAP": {m: v[0] for m, v in R.items()}, "params": {m: v[1] for m, v in R.items()}, "testc": tab,
                            "ci": {f"{a} - {b}": {g: [float(np.percentile(bs[(a, b)][g], 2.5)), float(np.percentile(bs[(a, b)][g], 97.5))] for g in ("1", "all")} for a, b in pairs}}
    json.dump(RES, open(out, "w"), indent=1); print(key, {m: round(v["all"], 2) for m, v in tab.items()}, flush=True)
if len(RES["settings"]) == len(SETTINGS):
    rules = [m for m in next(iter(RES["settings"].values()))["hold_mAP"] if m not in ("S", "oracle")]
    mh = {r: float(np.mean([s["hold_mAP"][r] for s in RES["settings"].values()])) for r in rules}; best = max(mh, key=mh.get); RES["best_common_rule"] = {"rule": best, "mean_hold_mAP": mh}
    S_ = RES["settings"]; g1 = sum(S_[k]["testc"]["oracle"]["1"] - S_[k]["testc"]["first"]["1"] >= -1.0 for k in S_); g2 = sum(S_[k]["testc"][best]["1"] - S_[k]["testc"]["S"]["1"] >= 1.0 for k in S_)
    g3 = sum(S_[k]["testc"][best]["all"] - S_[k]["testc"]["S"]["all"] >= -0.10 for k in S_); g4 = sum(all(S_[k]["testc"][best][g] >= S_[k]["testc"]["first"][g] for g in ("1", "2", "3-4", "5+")) for k in S_)
    RES["predictions"] = {"G1": {"count": int(g1), "pass": bool(g1 >= 8)}, "G2": {"count": int(g2), "pass": bool(g2 >= 7)}, "G3": {"count": int(g3), "pass": bool(g3 == 10)}, "G4": {"count": int(g4), "pass": bool(g4 >= 5)}}
    json.dump(RES, open(out, "w"), indent=1); print("best common rule", best, RES["predictions"])
