# Wave 1 (account 1, DINOv2-reg 448 features): continual run with extra outputs for
#  (2b) L-own vs L-acc on the classes of the FIRST task, (2c) U4-cl[G-naive] with z and b of reference B,
#  (3) G-wac / G-wac-pl (L3A-style weighted analytic classifier on our features) and U4-cl on top of them.
# Report only; nothing here is used to re-select anything. Predictions are fixed in the first cell.
import pickle, pandas as pd
FJ = sorted(glob.glob(f"{INPUT}/**/frozen_{BACKBONE}/frozen.json", recursive=True)); assert FJ, "NB4 frozen.json not found"
NB4P = json.load(open(FJ[0]))["params"]; PARAMS = {str(s): {k: NB4P[str(s)][k] for k in ["L_k", "L_eps", "G_lam"]} for s in SEEDS}
CFGW = dict(SEEDS=SEEDS, HOLDOUT_FRAC=HOLDOUT_FRAC, PROTOCOLS=PROTOCOLS, PL_GRID=PL_GRID, B_GRID=B_GRID, TOPK=TOPK, WAC=True)
JOBS = [("B40-C10", 0), ("B0-C10", 1)]
with guard("workers"):
    procs = []
    for prot, g in JOBS:
        job = dict(protocol=prot, feats=FEATS, dryrun=DRYRUN, cfg=CFGW, params=PARAMS, oneshot=False, no_reverse=True, out=f"{WORK}/_cl_{prot}")
        jf = f"{WORK}/_job_{prot}.json"; json.dump(job, open(jf, "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, f"{WORK}/worker_cl.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"worker rc {rcs}"
assert "workers" not in FAILED, "workers failed: stop"
dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
def masks(L, A, LG, cols):
    pos = L[:, cols]; neg = ~pos; a = A[:, cols]
    return {"area_small": neg | (pos & (a < 32 ** 2)), "area_medium": neg | (pos & (a >= 32 ** 2) & (a < 96 ** 2)), "area_large": neg | (pos & (a >= 96 ** 2)),
            "not_largest": neg | (pos & (LG[:, None] != np.array(cols)[None])), "all": np.ones_like(pos)}
def ap_masked(s, y, v):
    s = torch.tensor(s, dtype=torch.float32, device=dv); y = torch.tensor(y, device=dv); v = torch.tensor(v, device=dv)
    o = torch.argsort(-s, dim=0, stable=True); y = torch.gather(y, 0, o); v = torch.gather(v, 0, o); yv = (y & v).float()
    prec = yv.cumsum(0) / v.float().cumsum(0).clamp(min=1); npos = yv.sum(0); nval = v.float().sum(0)
    ap = (prec * yv).sum(0) / npos.clamp(min=1); ap[(npos == 0) | (npos == nval)] = float("nan"); return ap.cpu().numpy()
def ev(s, L, A, LG, cols, rows):
    m = masks(L, A, LG, cols); return {g: float(np.nanmean(ap_masked(s[rows][:, cols], L[rows][:, cols], m[g][rows])) * 100) for g in GR}
z = lambda x, st: (x - np.array(st[0])) / np.array(st[1])
Lv = META["val_labels"].astype(bool); AV = META["val_maxarea"]; LGv = META["val_largest_cls"]
ROWS = []; R_ = {}
with guard("evaluate_old_val"):
    for prot, _ in JOBS:
        for seed in SEEDS:
            R = pickle.load(open(f"{WORK}/_cl_{prot}_seed{seed}.pkl", "rb")); R_[(prot, seed)] = R
            TM, TB = R["main"]["tasks"], R["oracle"]["tasks"]; cls0 = list(TM[0]["classes"]); learned = []
            WV = [k for k in TM[0]["val"] if k.startswith("wac")]
            for t, rec in enumerate(TM):
                learned = learned + list(rec["classes"]); rows = Lv[:, learned].any(1); V = {k: v.astype(np.float32) for k, v in rec["val"].items()}; Zm = rec["zstats"]
                zb = TB[t]["zstats"]; bB = TB[0]["b"]["oracle"]
                M_ = {"G-naive": V["naive"], "L-cl": V["L"], "U4-cl[G-naive]": np.maximum(z(V["naive"], Zm["naive"]), z(V["L"], Zm["L"]) + TM[0]["b"]["naive"]),
                      "U4-cl[G-naive|z,b from B]": np.maximum(z(V["naive"], zb["oracle"]), z(V["L"], zb["L"]) + bB), "B oracle: G": TB[t]["val"]["oracle"].astype(np.float32)}
                for v in WV:
                    M_[f"G-{v}"] = V[v]; M_[f"U4-cl[G-{v}]"] = np.maximum(z(V[v], Zm[v]), z(V["L"], Zm["L"]) + TM[0]["b"][v])
                for name, s in M_.items():
                    for g, m in ev(s, Lv, AV, LGv, learned, rows).items(): ROWS.append({"part": "per_task", "protocol": prot, "method": name, "seed": seed, "task": t, "group": g, "mAP": m})
                # (2b) first-task classes: L-own (stats of task 1 only, frozen) vs L-acc (accumulated) after each task
                Lown = TM[0]["val"]["L"].astype(np.float32)
                for name, s in [("L-own", Lown), ("L-acc", V["L"])]:
                    for g, m in ev(s, Lv, AV, LGv, cls0, rows).items(): ROWS.append({"part": "task1_classes", "protocol": prot, "method": name, "seed": seed, "task": t, "group": g, "mAP": m})
DF = pd.DataFrame(ROWS); DF.to_csv(f"{WORK}/w1a_{BACKBONE}_old_val.csv", index=False)
lastT = {p: len(PROTOCOLS[p]) - 1 for p in PROTOCOLS}
def ps(part, prot, m, g, t=None):
    d = DF[(DF.part == part) & (DF.protocol == prot) & (DF.method == m) & (DF.group == g) & (DF.task == (lastT[prot] if t is None else t))].sort_values("seed"); return d["mAP"].to_numpy()
with guard("report_2b_2c"):
    for prot in PROTOCOLS:
        print(f"\n== (2b) {prot}: classes of task 1, L-own vs L-acc after each task (old val, KRT test set), mean over seeds")
        for g in GR:
            tr = {m: [ps("task1_classes", prot, m, g, t).mean() for t in range(lastT[prot] + 1)] for m in ["L-own", "L-acc"]}
            d = ps("task1_classes", prot, "L-acc", g) - ps("task1_classes", prot, "L-own", g)
            print(f"   {g:12s} L-own " + " ".join(f"{x:6.2f}" for x in tr["L-own"]) + " | L-acc " + " ".join(f"{x:6.2f}" for x in tr["L-acc"]) + f" | final L-acc - L-own {d.mean():+.2f}±{d.std(ddof=1):.2f}")
            RES.setdefault("2b", {})[f"{prot}|{g}"] = {"L-own": tr["L-own"], "L-acc": tr["L-acc"], "final_diff": [float(d.mean()), float(d.std(ddof=1))]}
        print(f"\n== (2c) {prot}: large objects at the last task: U4-cl[G-naive] with N-main/b-main vs with z,b of reference B; G-naive and B: G")
        for m in ["G-naive", "B oracle: G", "U4-cl[G-naive]", "U4-cl[G-naive|z,b from B]"]:
            print(f"   {m:28s} " + " ".join(f"{g}:{ps('per_task', prot, m, g).mean():6.2f}±{ps('per_task', prot, m, g).std(ddof=1):.2f}" for g in GR))
        rec_ = ps("per_task", prot, "U4-cl[G-naive|z,b from B]", "area_large").mean() - ps("per_task", prot, "U4-cl[G-naive]", "area_large").mean()
        gap = ps("per_task", prot, "G-naive", "area_large").mean() - ps("per_task", prot, "U4-cl[G-naive|z,b from B]", "area_large").mean()
        RES.setdefault("2c", {})[prot] = {"large_gain_from_B_zb": float(rec_), "remaining_gap_to_G": float(gap)}
        print(f"   large: z,b from B changes U4-cl by {rec_:+.2f}; remaining gap to G-naive {gap:+.2f} (report only, no threshold)")

# ---------- (3) unused val, final state: G-wac variants vs U4-cl ----------
with guard("unused_val"):
    U = sorted(glob.glob(f"{INPUT}/**/nb7*/**/feats_{BACKBONE}/val_lscore.npy", recursive=True)) or sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/val_lscore.npy", recursive=True))
    UD = os.path.dirname(U[0]); KJ = sorted(glob.glob(f"{INPUT}/**/cl_frozen_{BACKBONE}/final_state.json", recursive=True))[0]
    KEYS = json.load(open(KJ))["keys"]; FS6 = pickle.load(open(os.path.join(os.path.dirname(KJ), "final_state.pkl"), "rb"))
    MU = np.load(f"{UD}/meta.npz"); Lu = MU["val_labels"].astype(bool); Au = MU["val_maxarea"]; LGu = MU["val_largest_cls"]
    Xu = torch.tensor(np.concatenate([np.load(f"{UD}/val_cls.npy"), np.load(f"{UD}/val_meanpatch.npy")], 1), dtype=torch.float64, device=dv)
    LSu = np.load(f"{UD}/val_lscore.npy", mmap_mode="r"); print("unused val:", Lu.shape, "lscore heads", len(KEYS), "from", UD)
    rows_all = np.ones(len(Lu), bool); allc = list(range(Lu.shape[1])); UROWS = []; CHK = {}
    for prot, _ in JOBS:
        for seed in SEEDS:
            R = R_[(prot, seed)]["main"]; last = R["tasks"][-1]; Zm = last["zstats"]; b0 = R["tasks"][0]["b"]
            CHK[f"{prot}|{seed}"] = float(np.abs(R["final_WL"] - FS6[f"{prot}|main|{seed}"]["WL"]).max() / (np.abs(FS6[f"{prot}|main|{seed}"]["WL"]).max() + 1e-12))
            Lsc = np.asarray(LSu[KEYS.index(f"{prot}|main|{seed}")], dtype=np.float32)
            g = R["final_G"]["naive"]; Gn = ((Xu - torch.tensor(g["mu"], device=dv)) @ torch.tensor(g["W"], device=dv) + torch.tensor(g["yb"], device=dv)).cpu().numpy()
            M_ = {"G-naive": Gn, "L-cl": Lsc, "U4-cl[G-naive]": np.maximum(z(Gn, Zm["naive"]), z(Lsc, Zm["L"]) + b0["naive"])}
            Rb = torch.tensor(R["wac_R"], dtype=torch.float64, device=dv)
            for v, d in R["final_WAC"].items():
                F_ = torch.relu(Xu @ Rb) if "_buf" in v else Xu; s = (F_ @ torch.tensor(d["W"], dtype=torch.float64, device=dv)).cpu().numpy()
                M_[f"G-{v}"] = s; M_[f"U4-cl[G-{v}]"] = np.maximum(z(s, Zm[v]), z(Lsc, Zm["L"]) + b0[v])
            for name, s in M_.items():
                for gg, m in ev(s.astype(np.float32), Lu, Au, LGu, allc, rows_all).items(): UROWS.append({"protocol": prot, "method": name, "seed": seed, "group": gg, "mAP": m})
    RES["check_L-cl_equals_NB6"] = CHK; print("L-cl final weights vs NB6 (max rel. error):", CHK)
    UD_ = pd.DataFrame(UROWS); UD_.to_csv(f"{WORK}/w1a_{BACKBONE}_unused_val.csv", index=False)
    up = lambda prot, m, g: UD_[(UD_.protocol == prot) & (UD_.method == m) & (UD_.group == g)].sort_values("seed")["mAP"].to_numpy()
    for prot in PROTOCOLS:
        print(f"\n== (3) {prot}, unused val ({len(Lu)} images), final state")
        for m in sorted(UD_[UD_.protocol == prot].method.unique()):
            print(f"   {m:30s} " + " ".join(f"{g}:{up(prot, m, g).mean():6.2f}±{up(prot, m, g).std(ddof=1):.2f}" for g in GR))
        for v in [m[2:] for m in UD_.method.unique() if m.startswith("G-wac")]:
            for cand in ["U4-cl[G-naive]", f"U4-cl[G-{v}]"]:
                ds, dm = up(prot, cand, "area_small") - up(prot, f"G-{v}", "area_small"), up(prot, cand, "area_medium") - up(prot, f"G-{v}", "area_medium")
                ok = ds.mean() >= 2 and dm.mean() >= 3
                RES.setdefault("P_wac", {})[f"{prot}|{cand} vs G-{v}"] = {"small": float(ds.mean()), "medium": float(dm.mean()), "pass": bool(ok)}
                print(f"   PREDICTION {cand} vs G-{v}: small {ds.mean():+.2f} (>= +2), medium {dm.mean():+.2f} (>= +3) -> {'ĐÚNG' if ok else 'SAI'}")
