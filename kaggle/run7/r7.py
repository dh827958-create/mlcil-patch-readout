# RUN 7: global head in an expanded space. G-RP(D) = closed-form centred ridge on ReLU([CLS, mean patch] @ R), R ~ N(0, 1) of shape 1536 x D fixed with the
# NB4 recipe (torch.Generator(device).manual_seed(0 * 100003 + D)), lambda (relative, NB4 grid) chosen on the fixed holdout with the model fit on the
# non-holdout part, refit on all rows of the set. L head unchanged.
#  A: 72k, D in {5000, 10000, 20000}; S[RP], U4[RP] with D = 10000 (z from the holdout, b / alpha grids as the full run); LP-G, S[LP], U4[LP] from Run 5.
#  B: levels of P4 (parts), D = 10000; G, LP-G, S[LP] read from P4 (G also recomputed); G-RP and S[RP] computed here.
#  C: incremental G-RP-dedup (B40-C10, B0-C10), weights vs the batch fit, mAP after the last task.
# Gram matrices are accumulated over row chunks (fp32 products; fp64 sums for D <= 10000, fp32 sums for D = 20000 because of T4 memory), split over the
# available GPUs; the 72k x D features are never held at once. The D = 10000 pass goes part by part, so every P4 level and the 72k fit come from one pass.
import os, sys, json, glob, time, resource, gc
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
W_ = os.environ.get("NB2_WORK", "/kaggle/working")
src = open(f"{W_}/f2_merge.py").read(); exec(src[:src.index("# ============ 5. run")])
r6 = open(f"{W_}/r6_coco.py").read(); exec(r6[r6.index("EPA = 300"): r6.index("XT = FEAT")])           # boot(), tab()
T07 = time.time(); RES.update({"run": 7, "A": {"selected": {}}, "B": {}, "C": {}}); RES["predictions"] = {}
def save7(): json.dump(RES, open(f"{WORK}/results_run7_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save7
DS = [5000, 10000, 20000] if not DRYRUN else [64, 128, 256]; DMAIN = DS[1]; R_LAM = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]; R_EPS = R_LAM; RP_DIMS = []
DEVS = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] if dv.type == "cuda" else [dv]; print("devices", DEVS)
XALL = FEAT["train"].astype(np.float32); YALL = Ytr.astype(np.float32); XEV = {s: VF[s].astype(np.float32) for s in ["testc", "val_unused"]}
NPART_ROW = TR % NPARTS; HOLD = BLK["one|hold"].copy()
def rp_mat(D):
    g = torch.Generator(device=dv).manual_seed(0 * 100003 + D); return torch.randn(XALL.shape[1], D, generator=g, device=dv)
class Acc:
    """additive sums n, sum h, sum h h^T, sum y, sum h y^T (one accumulator per GPU; combined on dv)."""
    def __init__(s, D, dt): s.D, s.dt, s.a = D, dt, {}
    def _z(s, d): return {"n": 0.0, "s": torch.zeros(s.D, dtype=s.dt, device=d), "S": torch.zeros(s.D, s.D, dtype=s.dt, device=d),
                          "sy": torch.zeros(C, dtype=torch.float64, device=d), "SY": torch.zeros(s.D, C, dtype=torch.float64, device=d)}
    def add(s, rows, R, Ymat=None, gram=True, CH=2048):
        s.a.setdefault(DEVS[0], s._z(DEVS[0])); Yr = YALL if Ymat is None else Ymat; rows = np.asarray(rows); RS = {d: (R if d == R.device else R.to(d)) for d in DEVS}
        for i, a0 in enumerate(range(0, len(rows), CH)):
            d = DEVS[i % len(DEVS)]; r_ = rows[a0:a0 + CH]; t = s.a.setdefault(d, s._z(d)); h = torch.relu(torch.tensor(XALL[r_], device=d) @ RS[d]); y = torch.tensor(Yr[r_], device=d)
            t["n"] += float(len(r_)); t["sy"] += y.sum(0).double(); t["SY"] += (h.T @ y).double()
            if gram: t["s"] += h.sum(0).to(s.dt); t["S"] += (h.T @ h).to(s.dt)
            del h
        return s
    def get(s):
        out = None
        for d, t in s.a.items():
            t = {k: (v.to(dv, copy=True) if torch.is_tensor(v) else v) for k, v in t.items()}; out = t if out is None else {k: out[k] + t[k] for k in out}   # copy: callers may modify in place
        return out
def addsums(a, b): return {k: a[k] + b[k] for k in a}
def solve_eig(st, inplace=False):
    """centred ridge from sums, one eigendecomposition for every lambda (as NB4's Ridge: fp64 up to 2048 dims, fp32 above).
    inplace: centre st["S"] in place (st is not used afterwards; saves one D x D copy)."""
    n = st["n"]; mu = st["s"].double() / n; D = mu.shape[0]; dt = torch.float64 if D <= 2048 else torch.float32
    Gc = st["S"].sub_((n * torch.outer(mu, mu)).to(st["S"].dtype)) if inplace else st["S"] - (n * torch.outer(mu, mu)).to(st["S"].dtype); yb = st["sy"] / n; XtY = st["SY"] - n * torch.outer(mu, yb)
    scale = float(torch.trace(Gc)) / D; ev, V = torch.linalg.eigh(Gc.to(dt)); del Gc; B = V.T @ XtY.to(dt)
    return lambda r: (mu.float(), (V @ (B / (ev + r * scale)[:, None])).float(), yb.float())
def solve64(st, r):   # same centred ridge, fp64 direct solve (weights of T5)
    n = st["n"]; mu = st["s"].double() / n; Gc = st["S"].double() - n * torch.outer(mu, mu); yb = st["sy"] / n; XtY = st["SY"] - n * torch.outer(mu, yb); D = Gc.shape[0]
    Gc += r * torch.trace(Gc) / D * torch.eye(D, dtype=Gc.dtype, device=dv); return mu, torch.linalg.solve(Gc, XtY), yb
def predict(m, X, R, CH=4096):
    mu, W, yb = m; out = []
    for a in range(0, len(X), CH): out.append(((torch.relu(torch.tensor(X[a:a + CH], device=dv) @ R) - mu) @ W + yb).cpu().numpy())
    return np.concatenate(out).astype(np.float64)
def select(sf, sh, hold_rows, R, tag):
    """lambda on the holdout from the fit-only sums, then refit on fit + holdout."""
    t = time.time(); sh = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in sh.items()}; fsol = solve_eig(sf); Yh = YALL[hold_rows].astype(np.uint8); Xh = XALL[hold_rows]
    g = {r: mAP(predict(fsol(r), Xh, R), Yh) for r in R_LAM}; rb = max(g, key=g.get); hz = predict(fsol(rb), Xh, R); del fsol; gc.collect()
    if dv.type == "cuda": torch.cuda.empty_cache()
    for k in sf: sf[k] = sf[k] + sh[k] if not torch.is_tensor(sf[k]) else sf[k].add_(sh[k].to(dv))   # fit + holdout, in place (memory at D = 20000)
    del sh; m = solve_eig(sf, inplace=True)(rb); print(f"[{tag}] G-RP({R.shape[1]}): r={rb} hold {g[rb]:.2f} (solve {time.time() - t:.0f}s)", flush=True)
    if dv.type == "cuda": torch.cuda.empty_cache()
    return m, rb, g[rb], hz
def unions(hz_g, hz_l, Yh):
    zg, zl = (hz_g.mean(0), hz_g.std(0) + 1e-8), (hz_l.mean(0), hz_l.std(0) + 1e-8); a_, b_ = (hz_g - zg[0]) / zg[1], (hz_l - zl[0]) / zl[1]
    gb = {x: mAP(np.maximum(a_, b_ + x), Yh) for x in B_GRID}; bb = max(gb, key=gb.get); ga = {x: mAP(a_ + x * b_, Yh) for x in A_GRID}; aa = max(ga, key=ga.get); return zg, zl, bb, aa
def mem():
    g = max((torch.cuda.max_memory_allocated(d) for d in DEVS), default=0) / 1e9 if dv.type == "cuda" else 0
    return {"gpu_max_alloc_GB_per_device": round(g, 2), "n_gpu": len(DEVS) if dv.type == "cuda" else 0, "cpu_max_rss_GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}
LEVELS = {8: [[0], [0, 1], [0, 1, 2, 3], list(range(8))], 4: [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3]]}[NPARTS]
# ================= closed-form heads of every level (G, L, S, U4 as P4) and of 72k =================
with guard("noncl"):
    t = time.time(); MOD, SEL, ZS = run_noncl("one|hold", "one|nonhold", "72k"); HS72 = dict(LAST_HS); H72 = LAST_H
    NC = {s: noncl_scores(MOD, SEL, ZS, s) for s in XEV}; RES["A"]["selected"].update({"G": SEL["2_cls+meanpatch"]["r_lam"], "L_eps": SEL["4"]["r_eps"], "L_k": SEL["4"]["k"]})
    ALL = dict(TR=TR, FT=FEAT["train"], PS=PS, Y=Ytr, BLK=BLK, BS=BS); PST = PSET.pop("train", None); del PST; gc.collect(); LV = {}
    for parts in LEVELS:
        lv = str(len(parts)); m_ = np.isin(NPART_ROW, parts)
        TR = ALL["TR"][m_]; FEAT["train"] = ALL["FT"][m_]; PS = ALL["PS"][m_]; Ytr = ALL["Y"][m_]; BLK = {"one|hold": HOLD[m_], "one|nonhold": ~HOLD[m_]}; BS = {}
        for p in parts:
            z = np.load(f"{INV[p][0]}/blocks.npz")
            for b in ["one|hold", "one|nonhold"]: BS.setdefault(b, {}); BS[b]["spp"] = BS[b].get("spp", 0) + z[f"{b}|spp"].astype(np.float64)
        PSET["train"] = PatchSet("train", TR, None, True); MODl, SELl, ZSl = run_noncl("one|hold", "one|nonhold", f"lvl {lv}")
        LV[lv] = {"parts": parts, "n": int(m_.sum()), "hold_rows": np.where(m_)[0][LAST_H], "HL": LAST_HS["4"], "sc": noncl_scores(MODl, SELl, ZSl, "testc")}
        del PSET["train"], MODl; gc.collect()
    TR, FEAT["train"], PS, Ytr, BLK, BS = ALL["TR"], ALL["FT"], ALL["PS"], ALL["Y"], ALL["BLK"], ALL["BS"]; del ALL; gc.collect()
    assert (LV[str(len(LEVELS[-1]))]["hold_rows"] == H72).all(); RES["seconds_noncl"] = round(time.time() - t, 1)
# ================= D = 10000 pass, part by part: B levels and the 72k model of A =================
with guard("B"):
    t = time.time(); P4 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run6_p4_{BACKBONE}.json", recursive=True))[0]))
    R10 = rp_mat(DMAIN); AF = Acc(DMAIN, torch.float64); AH = Acc(DMAIN, torch.float64); done = []
    for parts in LEVELS:
        lv = str(len(parts)); tl = time.time()
        for p in [q for q in parts if q not in done]:
            AF.add(np.where((NPART_ROW == p) & ~HOLD)[0], R10); AH.add(np.where((NPART_ROW == p) & HOLD)[0], R10); done.append(p)
        tsum = time.time() - tl; sf, sh = AF.get(), AH.get(); assert sf["n"] + sh["n"] == LV[lv]["n"]
        hr = LV[lv]["hold_rows"]; m, rb, hm, hz = select(sf, sh, hr, R10, f"B lvl {lv}"); del sf, sh
        zg, zl, bR, aR = unions(hz, LV[lv]["HL"], YALL[hr].astype(np.uint8)); grp_ = predict(m, XEV["testc"], R10); sc = LV[lv]["sc"]
        zr = (grp_ - zg[0]) / zg[1]; zLRP = (sc["(4)"] - zl[0]) / zl[1]; p4 = P4["levels"][lv]["testc"]
        RES["B"][lv] = {"parts": parts, "n_train": LV[lv]["n"], "G": tab(sc["(2)"], EV["testc"]), "G-RP": tab(grp_, EV["testc"]), "S[RP]": tab(zr + aR * zLRP, EV["testc"]),
                        "U4[RP]": tab(np.maximum(zr, zLRP + bR), EV["testc"]), "LP-G (P4)": p4["LP-G"], "S[LP] (P4)": p4["S[LP]"], "G (P4)": p4["G"],
                        "selected": {"G-RP_lambda": rb, "G-RP_hold_mAP": hm, "U4[RP]_b": bR, "S[RP]_alpha": aR}, "seconds_sums": round(tsum, 1), "seconds_total": round(time.time() - tl, 1), **mem()}
        RES["checks"][f"B_G_vs_P4_level{lv}_max_abs"] = max(abs(RES["B"][lv]["G"][g] - p4["G"][g]) for g in GR)
        print(f"[B lvl {lv}] n={LV[lv]['n']} G {RES['B'][lv]['G']['all']:.2f} G-RP {RES['B'][lv]['G-RP']['all']:.2f} S[RP] {RES['B'][lv]['S[RP]']['all']:.2f} "
              f"LP-G {p4['LP-G']['all']:.2f} S[LP] {p4['S[LP]']['all']:.2f} ({time.time() - tl:.0f}s)", flush=True); save7()
    RPM = {DMAIN: (R10, m, hz, rb, hm, round(time.time() - t, 1))}; BATCH = addsums(AF.get(), AH.get()); del AF, AH; gc.collect(); RES["B"]["seconds"] = round(time.time() - t, 1)
# ================= A: 72k, the other D =================
with guard("A"):
    t = time.time(); F72 = np.where(~HOLD)[0]
    for D in [x for x in DS if x != DMAIN]:
        td = time.time(); R = rp_mat(D); dt = torch.float64 if D <= 10000 else torch.float32; sf = Acc(D, dt).add(F72, R).get(); sh = Acc(D, dt).add(H72, R).get()
        m, rb, hm, hz = select(sf, sh, H72, R, "A"); del sf, sh; gc.collect(); RPM[D] = (R, m, hz, rb, hm, round(time.time() - td, 1))
    for D in DS: RES["A"]["selected"][f"G-RP({D})"] = {"r_lam": RPM[D][3], "hold_mAP": RPM[D][4], "seconds": RPM[D][5]}
    R5 = np.load(sorted(glob.glob(f"{INPUT}/**/run5_{BACKBONE}_lpg_scores.npz", recursive=True))[0]); J5 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run5_{BACKBONE}.json", recursive=True))[0]))
    assert (R5["testc_ids"] == TC).all() and (R5["val_unused_ids"] == L["val_unused_ids"]).all()
    aLP, bLP = J5["A2"]["S[LP]_alpha"], J5["A2"]["U4[LP]_b"]; R, m, hz = RPM[DMAIN][:3]; Yh = YALL[H72].astype(np.uint8); zg, zl, bRP, aRP = unions(hz, HS72["4"], Yh)
    RES["A"]["selected"].update({"U4[RP]_b": bRP, "S[RP]_alpha": aRP, "S[LP]_alpha": aLP, "U4[LP]_b": bLP}); GM = f"G-RP({DMAIN})"
    for s in XEV:
        zL = (NC[s]["(4)"] - ZS["4"][0]) / ZS["4"][1]; zLRP = (NC[s]["(4)"] - zl[0]) / zl[1]; lp = R5[f"{s}_LP_G"].astype(np.float64); zLP = R5[f"{s}_z_LP"].astype(np.float64)
        d = {"G": NC[s]["(2)"], **{f"G-RP({D})": predict(RPM[D][1], XEV[s], RPM[D][0]) for D in DS}, "LP-G": lp, "L": NC[s]["(4)"], "S": NC[s]["S"], "U4": NC[s]["U4"]}
        zr = (d[GM] - zg[0]) / zg[1]; d["S[RP]"] = zr + aRP * zLRP; d["U4[RP]"] = np.maximum(zr, zLRP + bRP); d["S[LP]"] = zLP + aLP * zL; d["U4[LP]"] = np.maximum(zLP, zL + bLP)
        RES["A"][s] = {k: tab(v, EV[s]) for k, v in d.items()}
        RES["A"][f"ci_{s}"] = boot({k: d[k] for k in ["G", GM, "LP-G", "S[RP]", "S[LP]", "U4[RP]"]}, EV[s], [(GM, "G"), (GM, "LP-G"), ("S[RP]", GM), ("S[RP]", "S[LP]"), ("U4[RP]", "S[RP]")])
        for k, v in RES["A"][s].items(): print(f"[A {s}] {k:13s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    t5 = J5["A2"]["tables"]["testc"]; RES["checks"]["A_vs_run5_testc_max_abs"] = {k: max(abs(RES["A"]["testc"][k][g] - t5[k][g]) for g in GR) for k in ["G", "LP-G", "S", "U4", "S[LP]", "U4[LP]"] if k in t5}
    RES["checks"]["A_G-RP10000_vs_B_level_full_testc_max_abs"] = max(abs(RES["A"]["testc"][GM][g] - RES["B"][str(len(LEVELS[-1]))]["G-RP"][g]) for g in GR)
    print("checks", RES["checks"]); RES["A"]["seconds"] = round(time.time() - t, 1); RES["A"]["memory"] = mem()
    T = RES["A"]["testc"]
    for k, (a_, b_, th) in {"T1": (GM, "G", 1.0), "T2": (GM, "LP-G", -1.0), "T3": ("S[RP]", GM, 1.0)}.items():
        dd = T[a_]["all"] - T[b_]["all"]; RES["predictions"][k] = {"diff": dd, "thr": th, "pass": bool(dd >= th)}; print(k, round(dd, 3), "->", "ĐÚNG" if dd >= th else "SAI")
    lvs = [str(len(p)) for p in LEVELS]; d0 = RES["B"][lvs[0]]["G-RP"]["all"] - RES["B"][lvs[0]]["G"]["all"]; d1 = T[GM]["all"] - T["G"]["all"]
    RES["predictions"]["T4"] = {"smallest_level": d0, "full_72k": d1, "pass": bool(d1 > d0)}; print("T4", round(d0, 3), round(d1, 3), "->", "ĐÚNG" if d1 > d0 else "SAI"); save7()
    for D in [x for x in DS if x != DMAIN]: del RPM[D]
    gc.collect(); torch.cuda.empty_cache() if dv.type == "cuda" else None
# ================= C: incremental G-RP-dedup (D = 10000), weights vs the batch fit =================
with guard("C"):
    t = time.time(); R = R10; rb = RPM[DMAIN][3]; bmu, bW, byb = solve64(BATCH, rb); RES["C"]["lambda"] = rb; RES["C"]["batch_n"] = BATCH["n"]; del BATCH; gc.collect()
    for p, tasks in PROT.items():
        tp = time.time(); AG = Acc(DMAIN, torch.float64); AX = Acc(DMAIN, torch.float64)
        for ti, cls in enumerate(tasks):   # task by task: Gram, n, sum h from first appearances; X^T Y, sum y as G-naive (task labels of every image of the task)
            ded = np.where(BLK[f"{p}|t{ti}|ded|hold"] | BLK[f"{p}|t{ti}|ded|nonhold"])[0]; rep = np.where(BLK[f"{p}|t{ti}|rep|hold"] | BLK[f"{p}|t{ti}|rep|nonhold"])[0]
            Yt = np.zeros_like(YALL); Yt[:, cls] = YALL[:, cls]; AG.add(ded, R, Yt); AX.add(rep, R, Yt, gram=False); del Yt
        g_, x_ = AG.get(), AX.get(); acc = {"n": g_["n"], "s": g_["s"], "S": g_["S"], "sy": x_["sy"], "SY": x_["SY"]}; del AG, AX, g_, x_; gc.collect()
        mu, W, yb = solve64(acc, rb); rel = float((W - bW).abs().max() / bW.abs().max()); RES["C"][p] = {"W_max_rel_vs_batch_fp64": rel, "W_max_abs": float((W - bW).abs().max()),
            "mu_max_abs": float((mu - bmu).abs().max()), "yb_max_abs": float((yb - byb).abs().max()), "n_dedup": acc["n"]}; del W
        im = solve_eig(acc)(rb); del acc; gc.collect(); RES["C"][p].update({s: tab(predict(im, XEV[s], R), EV[s]) for s in XEV}); RES["C"][p]["seconds"] = round(time.time() - tp, 1)
        print(f"[C {p}] n_dedup {RES['C'][p]['n_dedup']:.0f} weights vs batch: max rel {rel:.2e}; test-C all {RES['C'][p]['testc']['all']:.2f} ({time.time() - tp:.0f}s)", flush=True); save7()
        if dv.type == "cuda": torch.cuda.empty_cache()
    RES["C"]["batch_testc_A"] = RES["A"]["testc"][f"G-RP({DMAIN})"] if "testc" in RES["A"] else None; RES["C"]["seconds"] = round(time.time() - t, 1)
    mx = max(RES["C"][p]["W_max_rel_vs_batch_fp64"] for p in PROT); RES["predictions"]["T5"] = {"max_rel": mx, "pass": bool(mx < 1e-5)}; print("T5", mx, "->", "ĐÚNG" if mx < 1e-5 else "SAI")
RES["memory"] = mem(); RES["seconds_run7"] = round(time.time() - T07, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save7(); print("status", RES["status"], RES["seconds_run7"], "s", RES["memory"])
