"""RUN 18 combination (CPU): patch heads of the RUN 18 notebook (w = RUN 10 L[RP 8192], refined G / L of the selected (rho, rounds), box-based w^obj of RUN 16 B)
alone and in unions with Ridge G (recomputed in RUN 18), LP-G and AP (stored 9k scores of RUN 16, same holdout / test-C ids).
Unions: z(base) + alpha z(patch), z statistics and alpha on the holdout (grid of RUN 10 S); alpha = 1 for AP. test-C: area groups (small / medium / large, all)
and class-count groups (1 / 2 / 3-4 / 5+, convention of r10_count.py); weighted paired bootstrap (1000, RandomState(0)) of refined - w for every reported cell.
usage: python r18_combine.py <backbone> <lists npz> <instances_train2014.json> <run18 out dir> <run16 9k npz> <run16b test-C npz> <out json>"""
import sys, os, json, glob, numpy as np, torch
BK, LF, ANN, D18, R16, R16B, OUT = sys.argv[1:8]; torch.set_num_threads(int(os.environ.get("NT", os.cpu_count()))); NB = int(os.environ.get("NB", 1000))
L = dict(np.load(LF)); C = 80; Ylab = np.unpackbits(L["train_labels_packed"], axis=1)[:, :C].astype(bool); row = {int(i): r for r, i in enumerate(L["train_ids"])}; lab = lambda ids: Ylab[[row[int(i)] for i in ids]]
A_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]; BOX_SMALL = {"dino": -3.69, "dinov3b": -6.43}
def mapf(S, Y):
    s = torch.as_tensor(S, dtype=torch.float32); y = torch.as_tensor(Y); o = torch.argsort(-s, dim=0, stable=True); yo = torch.gather(y, 0, o).double()
    npos = yo.sum(0); prec = yo.cumsum(0) / torch.arange(1, len(yo) + 1, dtype=torch.float64)[:, None]; ap = (prec * yo).sum(0) / npos.clamp(min=1); ok = (npos > 0) & (npos < len(yo)); return float(ap[ok].mean() * 100)
J = json.load(open(glob.glob(f"{D18}/results_run18_{BK}.json")[0])); H = dict(np.load(f"{D18}/run18_9k_{BK}_hold.npz")); T = dict(np.load(f"{D18}/run18_9k_{BK}_testc.npz")); T.update(np.load(f"{D18}/run18_9k_{BK}_testc_inc.npz"))
z16 = np.load(R16); zb = np.load(R16B); HID, TC = H["hold_ids"], T["testc_ids"]; assert (z16["hold_ids"] == HID).all() and (z16["testc_ids"] == TC).all() and (zb["ids"] == TC).all()
Yh, YT = lab(HID), lab(TC); f64 = lambda a: a.astype(np.float64)
def cmp(a, b):   # size of the difference of two score matrices (test-C)
    d = np.abs(f64(a) - f64(b)); ma, mb = mapf(f64(a), YT), mapf(f64(b), YT)
    return {"maxabs": float(d.max()), "p99.9": float(np.percentile(d, 99.9)), "max_rel": float(d.max() / np.abs(f64(b)).max()), "std": float(f64(a).std()), "mAP_a": ma, "mAP_b": mb, "mAP_diff": ma - mb}
CK = {"w_obj: run18 - run16b": cmp(T["w_obj"], zb["w_obj"]), "w: run18 - run16b": cmp(T["w"], zb["w"]), "w: run16b - run16 rebuilt": cmp(zb["w"], z16["testc_L"]),
      "w_hold_maxabs_vs_run16_hold_L": float(np.abs(H["w"] - z16["hold_L"]).max())}
# w_obj check (changed by the user after the first DINOv3-B run, from max |diff| <= 1e-3): max |diff| <= 1e-3 x std of the RUN 18 w_obj test-C scores and |mAP all diff| <= 0.01
x = CK["w_obj: run18 - run16b"]; CK["w_obj_threshold"] = {"maxabs_limit": 1e-3 * x["std"], "mAP_limit": 0.01}; CK["w_obj_pass"] = bool(x["maxabs"] <= 1e-3 * x["std"] and abs(x["mAP_diff"]) <= 0.01)
print("checks", CK, flush=True)
if not CK["w_obj_pass"]: json.dump({"status": "STOP: w_obj test-C scores differ from RUN 16 B", "checks": CK}, open(OUT, "w"), indent=1); sys.exit("w_obj check failed: stop")
SEL = J["selected"]; PB = {"w": "w", "G": SEL["G"]["name"], "L": SEL["L"]["name"], "w_obj": "w_obj"}; BASE = {"Ridge": "G", "LP": "LP-G", "AP": "AP"}
HS = {"G": f64(H["G"]), "LP-G": f64(z16["hold_LP-G"]), "AP": f64(z16["hold_AP"])}; TS = {"G": f64(T["G"]), "LP-G": f64(z16["testc_LP-G"]), "AP": f64(z16["testc_AP"])}
zs = lambda h: (h.mean(0), h.std(0) + 1e-8); zz = lambda a, s: (a - s[0]) / s[1]; M = {}; ALPHA = {}
for p, k in PB.items(): M[f"patch {p}"] = f64(T[k])
for b, bk_ in BASE.items():
    for p, k in PB.items():
        sb, sp = zs(HS[bk_]), zs(f64(H[k]))
        if b == "AP": a = 1.0; curve = None
        else: curve = {x: mapf(zz(HS[bk_], sb) + x * zz(f64(H[k]), sp), Yh) for x in A_GRID}; a = max(curve, key=curve.get)
        ALPHA[f"{b}+{p}"] = {"alpha": a, "at_grid_edge": (a in (A_GRID[0], A_GRID[-1])) if curve else None, "hold_mAP": curve[a] if curve else mapf(zz(HS[bk_], sb) + zz(f64(H[k]), sp), Yh), "curve": curve}
        M[f"{b}+{p}"] = zz(TS[bk_], sb) + a * zz(f64(T[k]), sp)
EXTRA = {}   # P7 / P8: rounds 1 and 2 at the selected rho, incremental L
for v in ("G", "L"):
    rho = SEL[v]["rho"]
    for r in (1, 2): EXTRA[f"patch {v} r{r} rho{rho}"] = f64(T[f"{v} r{r} rho{rho}"])
EXTRA["patch Linc sel"] = f64(T["Linc" + SEL["L"]["name"][1:]])
# ---- groups (RUN 17 code) ----
Jc = json.load(open(ANN)); cats = sorted(Jc["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: i for i, c_ in enumerate(cats)}; rr = {int(i): r for r, i in enumerate(TC)}
A = np.zeros((len(TC), C), np.float32); big = np.full(len(TC), -1); bestA = np.full(len(TC), -1.0)
for a_ in Jc["annotations"]:
    r = rr.get(a_["image_id"])
    if r is None or a_["iscrowd"]: continue
    c_ = cid[a_["category_id"]]; A[r, c_] = max(A[r, c_], a_["area"])
    if a_["area"] > bestA[r]: bestA[r] = a_["area"]; big[r] = c_
del Jc; neg = ~YT; nT = YT.sum(1)
GRP = {"all": np.ones_like(YT), "1": neg | (YT & (nT == 1)[:, None]), "2": neg | (YT & (nT == 2)[:, None]), "3-4": neg | (YT & ((nT >= 3) & (nT <= 4))[:, None]), "5+": neg | (YT & (nT >= 5)[:, None]),
       "area_small": neg | (YT & (A < 32 ** 2)), "area_medium": neg | (YT & (A >= 32 ** 2) & (A < 96 ** 2)), "area_large": neg | (YT & (A >= 96 ** 2))}
Yt = torch.tensor(YT); N = len(YT)
def prep(S):
    o = torch.argsort(-torch.tensor(S, dtype=torch.float32), dim=0, stable=True); return o, torch.gather(Yt, 0, o).double(), {g_: torch.gather(torch.tensor(Mk), 0, o).double() for g_, Mk in GRP.items()}
def apw(w, P, g_):
    o, yo, vo = P; ww = w[o] * vo[g_]; wy = ww * yo; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
    for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
    npos = wy.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == ww.sum(0))] = float("nan"); return float(torch.nanmean(a)) * 100
ALL = {**M, **EXTRA}; P_ = {m: prep(s) for m, s in ALL.items()}; one = torch.ones(N, dtype=torch.float64); TAB = {m: {g_: apw(one, P_[m], g_) for g_ in GRP} for m in ALL}
for m, v in TAB.items(): print(f"{m:22s} " + " ".join(f"{g_}:{v[g_]:6.2f}" for g_ in GRP), flush=True)
TAB["patch Linc sel"]["all_exact"] = mapf(EXTRA["patch Linc sel"], YT); TAB["patch L"]["all_exact"] = mapf(M["patch L"], YT)
# ---- bootstrap: refined - w, every reported cell ----
CELLS = [(f"patch {v}", "patch w", g_) for v in ("G", "L") for g_ in GRP] + [(f"{b}+{v}", f"{b}+w", g_) for b in BASE for v in ("G", "L") for g_ in ("all", "1")]
need = sorted({(m, g_) for a_, b_, g_ in CELLS for m in (a_, b_)}); bs = {c: np.zeros(NB) for c in CELLS}; gen = np.random.RandomState(0)
for b in range(NB):
    w = torch.tensor(np.bincount(gen.randint(0, N, N), minlength=N), dtype=torch.float64); cc = {k: apw(w, P_[k[0]], k[1]) for k in need}
    for c in CELLS: bs[c][b] = cc[(c[0], c[2])] - cc[(c[1], c[2])]
    if b % 100 == 0: print("boot", b, flush=True)
CI = {f"{a_} - {b_} | {g_}": {"diff": TAB[a_][g_] - TAB[b_][g_], "ci": [float(np.percentile(bs[(a_, b_, g_)], 2.5)), float(np.percentile(bs[(a_, b_, g_)], 97.5))]} for a_, b_, g_ in CELLS}
# ---- predictions and stop threshold, per version ----
d = lambda a_, b_, g_="all": TAB[a_][g_] - TAB[b_][g_]; cosm = J["cos_S_median"]; PR = {}; STOP = {}
for v in ("G", "L"):
    R_ = d(f"patch {v}", "patch w", "1") / d("patch w_obj", "patch w", "1"); ds = d(f"patch {v}", "patch w", "area_small"); rho = SEL[v]["rho"]
    r21 = TAB[f"patch {v} r2 rho{rho}"]["all"] - TAB[f"patch {v} r1 rho{rho}"]["all"]
    PR[v] = {"P1": {"cos_median": cosm[PB[v]], "cos_median_w": cosm["w"], "pass": bool(cosm[PB[v]] >= 0.70)},
             "P2": {"R": R_, "pass": bool(0.30 <= R_ <= 0.60)},
             "P3": {"diff_small": ds, "box_ref_run16b": BOX_SMALL[BK], "box_here": d("patch w_obj", "patch w", "area_small"), "pass": bool(BOX_SMALL[BK] < ds < 0)},
             "P4": {"diff_all": d(f"patch {v}", "patch w"), "pass": bool(-0.3 <= d(f"patch {v}", "patch w") <= 1.0)},
             "P5": {"diff_all": d(f"Ridge+{v}", "Ridge+w"), "pass": bool(d(f"Ridge+{v}", "Ridge+w") >= -0.1)},
             "P7": {"rho": rho, "r2_minus_r1_testc": r21, "r2_minus_r1_hold": J["hold_mAP"][f"{v} r2 rho{rho}"] - J["hold_mAP"][f"{v} r1 rho{rho}"], "pass": bool(r21 < 0.3)}}
    STOP[v] = {"R": R_, "patch_diff_all": d(f"patch {v}", "patch w"), "ridge_diff_all": d(f"Ridge+{v}", "Ridge+w"),
               "reached": bool(R_ >= 0.5 and d(f"patch {v}", "patch w") >= 0 and d(f"Ridge+{v}", "Ridge+w") >= 0)}
PR["P6"] = {"L_minus_G": d("patch L", "patch G"), "pass": bool(abs(d("patch L", "patch G")) <= 0.3)}
p8 = TAB["patch Linc sel"]["all_exact"] - TAB["patch L"]["all_exact"]; PR["P8"] = {"mAP_diff_testc": p8, "pass": bool(abs(p8) < 1e-3)}
json.dump({"status": "OK", "backbone": BK, "checks": CK, "selected": SEL, "alpha": ALPHA, "testc": TAB, "ci": CI, "predictions": PR, "stop": STOP,
           "n": {"hold": int(len(HID)), "testc": int(N), "bootstrap": NB}}, open(OUT, "w"), indent=1, default=float)
print("predictions", json.dumps(PR, default=float), "\nstop", STOP, flush=True)
