# Continual supplement: global head WITHOUT repeated counting (G-dedup), on the stored 20k features (no image re-extracted).
#  JOB 1: G-dedup (Gram adds each image once, at its first task; X^T Y as G-naive), U4-cl[G-dedup] (L-cl, N-main, b-main),
#         L-dedup (global patch statistics once per image). Checks (a) vs reference A, (b) vs once-trained ridge per task.
#  JOB 2 (DINOv2-B only, optional): protocol without repeated images (each image in ONE task, seed 0).
# A and B rows are read from NB6 (old val, per task) and NB7 (unused val) of the same backbone; nothing is re-selected.
import pickle, pandas as pd
FJ = sorted(glob.glob(f"{INPUT}/**/frozen_{BACKBONE}/frozen.json", recursive=True)); assert FJ, "NB4 frozen.json not found"
NB4P = json.load(open(FJ[0]))["params"]; PARAMS = {str(s): {k: NB4P[str(s)][k] for k in ["L_k", "L_eps", "G_lam"]} for s in SEEDS}
CFGW = dict(SEEDS=SEEDS, HOLDOUT_FRAC=HOLDOUT_FRAC, PROTOCOLS=PROTOCOLS, PL_GRID=PL_GRID, B_GRID=B_GRID, TOPK=TOPK, DEDUP=True, GV_MAIN=["naive"])
PROTS = list(PROTOCOLS)
N6 = sorted(glob.glob(f"{INPUT}/**/nb6_{BACKBONE}_per_task_per_seed.csv", recursive=True)); assert N6, "NB6 per-task csv not found"
n6 = pd.read_csv(N6[0]); P6 = sorted(set(n6.protocol))
MISS = [p for p in PROTS if p not in P6]   # protocols NB6/NB7 did not run for this backbone: reference B computed here, A from NB6's one-shot state
print("protocols in NB6:", P6, "| B computed here for:", MISS); RES["protocols_without_NB6"] = MISS
def run_jobs(jobs):
    procs = []
    for prot, g, extra, tag in jobs:
        job = dict(protocol=prot, feats=FEATS, dryrun=DRYRUN, cfg=CFGW, params=PARAMS, oneshot=False, no_reverse=True, out=f"{WORK}/_{tag}_{prot}", tag=tag, **{"no_oracle": True, **extra})
        jf = f"{WORK}/_job_{tag}_{prot}.json"; json.dump(job, open(jf, "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, f"{WORK}/worker_cl.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"worker rc {rcs}"
with guard("job1_workers"):
    run_jobs([(p, i % 2, {"no_oracle": p not in MISS}, "dd") for i, p in enumerate(PROTS)])
assert "job1_workers" not in FAILED, "workers failed: stop"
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
def old_val_rows(TM, part, prot, seed, extra_ref=None):
    rows_out = []; learned = []
    for t, rec in enumerate(TM):
        learned = learned + list(rec["classes"]); rows = Lv[:, learned].any(1); V = {k: v.astype(np.float32) for k, v in rec["val"].items()}; Zm = rec["zstats"]; b0 = TM[0]["b"]
        M_ = {"G-naive": V["naive"], "L-cl": V["L"], "U4-cl[G-naive]": np.maximum(z(V["naive"], Zm["naive"]), z(V["L"], Zm["L"]) + b0["naive"])}
        if "dedup" in V:
            M_.update({"G-dedup": V["dedup"], "L-dedup": V["Ld"], "U4-cl[G-dedup]": np.maximum(z(V["dedup"], Zm["dedup"]), z(V["L"], Zm["L"]) + b0["dedup"]),
                       "U4-cl[G-dedup,L-dedup]": np.maximum(z(V["dedup"], Zm["dedup"]), z(V["Ld"], Zm["Ld"]) + b0["dedup|Ld"])})
        if extra_ref is not None:
            R = extra_ref[t]; VR = {k: v.astype(np.float32) for k, v in R["val"].items()}; ZR = R["zstats"]
            M_.update({"ref: G": VR["oracle"], "ref: L": VR["L"], "ref: U4": np.maximum(z(VR["oracle"], ZR["oracle"]), z(VR["L"], ZR["L"]) + extra_ref[0]["b"]["oracle"])})
        for name, s in M_.items():
            for g, m in ev(s, Lv, AV, LGv, learned, rows).items(): rows_out.append({"part": part, "protocol": prot, "method": name, "seed": seed, "task": t, "group": g, "mAP": m})
    return rows_out
ROWS = []; R_ = {}
with guard("job1_old_val"):
    for prot in PROTS:
        for seed in SEEDS:
            R = pickle.load(open(f"{WORK}/_dd_{prot}_seed{seed}.pkl", "rb")); R_[(prot, seed)] = R
            ROWS += old_val_rows(R["main"]["tasks"], "job1", prot, seed)
    KJ = sorted(glob.glob(f"{INPUT}/**/cl_frozen_{BACKBONE}/final_state.json", recursive=True)); FS6 = pickle.load(open(os.path.join(os.path.dirname(KJ[0]), "final_state.pkl"), "rb"))
    if MISS:   # A (one-shot state of NB6, scored here on the old val) and B (oracle run here) for protocols NB6 did not run
        Fo = torch.tensor(np.concatenate([np.load(f"{FEATS}/val_cls.npy"), np.load(f"{FEATS}/val_meanpatch.npy")], 1), dtype=torch.float64, device=dv)
        Po = np.load(f"{FEATS}/val_patch_pca.npy", mmap_mode="r")
        def lsc(WL, k):
            W = torch.tensor(WL, dtype=torch.float32, device=dv); o = []
            for a in range(0, Po.shape[0], 256): o.append((torch.tensor(np.asarray(Po[a:a + 256], dtype=np.float32), device=dv) @ W).topk(int(k), dim=1).values.mean(1).cpu().numpy())
            return np.concatenate(o)
        gpo = lambda g: ((Fo - torch.tensor(g["mu"], device=dv)) @ torch.tensor(g["W"], device=dv) + torch.tensor(g["yb"], device=dv)).cpu().numpy()
        for prot in MISS:
            for seed in SEEDS:
                st = FS6[f"A|{seed}"]; g = gpo(st["G"]["oracle"]); l_ = lsc(st["WL"], st["L_k"]); zm = st["zstats_main"]
                MA = {"A one-shot: G": g, "A one-shot: L": l_, "A one-shot: U4": np.maximum(z(g, zm["oracle"]), z(l_, zm["L"]) + st["b_main"]["oracle"])}
                learned = []
                for t, cls in enumerate(PROTOCOLS[prot]):
                    learned = learned + list(cls); rows = Lv[:, learned].any(1)
                    for name, s_ in MA.items():
                        for gg, m in ev(s_.astype(np.float32), Lv, AV, LGv, learned, rows).items(): ROWS.append({"part": "job1", "protocol": prot, "method": name, "seed": seed, "task": t, "group": gg, "mAP": m})
                TB = R_[(prot, seed)]["oracle"]["tasks"]; learned = []
                for t, rec in enumerate(TB):
                    learned = learned + list(rec["classes"]); rows = Lv[:, learned].any(1); V = {k: v.astype(np.float32) for k, v in rec["val"].items()}
                    MB = {"B oracle: G": V["oracle"], "B oracle: L": V["L"], "B oracle: U4": np.maximum(z(V["oracle"], rec["zstats"]["oracle"]), z(V["L"], rec["zstats"]["L"]) + TB[0]["b"]["oracle"])}
                    for name, s_ in MB.items():
                        for gg, m in ev(s_, Lv, AV, LGv, learned, rows).items(): ROWS.append({"part": "job1", "protocol": prot, "method": name, "seed": seed, "task": t, "group": gg, "mAP": m})
        del Fo
    n6 = n6[(n6.testset == "KRT") & n6.method.isin(["A one-shot: G", "A one-shot: L", "A one-shot: U4", "B oracle: G", "B oracle: L", "B oracle: U4", "G-naive", "L-cl", "U4-cl[G-naive]"])]
    DF = pd.DataFrame(ROWS)
    # reproduction: G-naive / L-cl / U4-cl[G-naive] here vs NB6 (same code path with DEDUP off) -> must be ~0
    mm = DF.merge(n6[n6.method.isin(["G-naive", "L-cl", "U4-cl[G-naive]"])][["protocol", "method", "seed", "task", "group", "mAP"]], on=["protocol", "method", "seed", "task", "group"], suffixes=("", "_nb6"))
    RES["check_reproduces_NB6_old_val_max_abs"] = float((mm.mAP - mm.mAP_nb6).abs().max()); print("G-naive/L-cl/U4-cl[G-naive] vs NB6 (old val, max |diff| mAP):", RES["check_reproduces_NB6_old_val_max_abs"], "rows", len(mm))
    ref = n6[n6.method.str.startswith(("A ", "B "))][["protocol", "method", "seed", "task", "group", "mAP"]].assign(part="job1")
    DF = pd.concat([DF, ref], ignore_index=True); DF.to_csv(f"{WORK}/dd_{BACKBONE}_old_val_per_task_per_seed.csv", index=False)
TABLE = ["G-naive", "G-dedup", "L-cl", "L-dedup", "U4-cl[G-naive]", "U4-cl[G-dedup]", "U4-cl[G-dedup,L-dedup]", "A one-shot: G", "A one-shot: U4", "B oracle: G", "B oracle: U4"]
with guard("job1_checks"):
    CK = {}
    for (prot, seed), R in R_.items():
        m = R["main"]; CK[f"{prot}|{seed}"] = {"a_vs_A_direct": m["dedup_vs_A_direct"], "b_per_task": m["dedup_checks"]}
    rel = lambda a, b: float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30)); ab = lambda a, b: float(np.abs(a - b).max())
    for (prot, seed), R in R_.items():
        A = FS6[f"A|{seed}"]["G"]["oracle"]; Gd = R["main"]["final_G"]["dedup"]
        CK[f"{prot}|{seed}"]["a_vs_A_NB6"] = {k: [ab(Gd[k], A[k]), rel(Gd[k], A[k])] for k in ["W", "mu", "yb"]}
        if f"{prot}|main|{seed}" in FS6:
            Gn6 = FS6[f"{prot}|main|{seed}"]["G"]["naive"]
            CK[f"{prot}|{seed}"]["G-naive_vs_NB6_W_rel"] = rel(R["main"]["final_G"]["naive"]["W"], Gn6["W"])
            CK[f"{prot}|{seed}"]["L-cl_vs_NB6_W_rel"] = rel(R["main"]["final_WL"], FS6[f"{prot}|main|{seed}"]["WL"])
        CK[f"{prot}|{seed}"]["L-dedup_vs_L-cl_W_rel"] = rel(R["main"]["final_WLd"], R["main"]["final_WL"])
    RES["dedup_checks"] = CK
    print("\n== check (a): G-dedup after the last task vs reference A's G (NB6 one-shot, all labels, every image once) — max abs / max rel error")
    for k, c in CK.items():
        print(f"   {k:14s} W {c['a_vs_A_NB6']['W'][0]:.3e}/{c['a_vs_A_NB6']['W'][1]:.3e}  mu {c['a_vs_A_NB6']['mu'][0]:.3e}  yb {c['a_vs_A_NB6']['yb'][0]:.3e} | vs direct one-shot ridge W rel {c['a_vs_A_direct']['W_abs_rel'][1]:.3e}"
              f" | images: N={c['a_vs_A_direct']['n_train']}, in some task={c['a_vs_A_direct']['n_in_some_task']}, counted once={c['a_vs_A_direct']['n_dedup']}, no label={c['a_vs_A_direct']['n_without_any_label']}")
    print("== check (b): after each task, G-dedup vs ridge trained once on the images seen so far (labels of learned classes) — max abs / rel error of W")
    for k, c in CK.items():
        print(f"   {k:14s} " + " ".join(f"t{d['task']}:{d['W_abs_rel'][0]:.2e}/{d['W_abs_rel'][1]:.2e}" for d in c["b_per_task"]))
    print("   max over everything (b): W rel", max(d["W_abs_rel"][1] for c in CK.values() for d in c["b_per_task"]))
    print("== G-naive vs the once-trained ridge (rel. W difference, for scale) and L-dedup vs L-cl (rel. W difference), per task:")
    for k, c in CK.items():
        print(f"   {k:14s} G-naive " + " ".join(f"{d['G-naive_vs_once_W_rel']:.2e}" for d in c["b_per_task"]) + " | L-dedup " + " ".join(f"{d['L-dedup_vs_L-cl_W_rel']:.2e}" for d in c["b_per_task"]))
    print("   reproduction vs NB6 final weights (rel): G-naive", max([c["G-naive_vs_NB6_W_rel"] for c in CK.values() if "G-naive_vs_NB6_W_rel" in c] or [float("nan")]),
          "L-cl", max([c["L-cl_vs_NB6_W_rel"] for c in CK.values() if "L-cl_vs_NB6_W_rel" in c] or [float("nan")]))
lastT = {p: len(PROTOCOLS[p]) - 1 for p in PROTOCOLS}
def ps(D_, part, prot, m, g, t=None):
    d = D_[(D_.part == part) & (D_.protocol == prot) & (D_.method == m) & (D_.group == g) & (D_.task == (lastT[prot] if t is None else t))].sort_values("seed"); return d["mAP"].to_numpy()
with guard("job1_report_old_val"):
    for prot in PROTS:
        print(f"\n===== JOB 1 {prot}{' (cấu hình suy ra)' if prot == 'B0-C10' else ''}: old val (KRT test set), mAP after each task, mean over seeds | final ± SD")
        for g in GR:
            print(f"-- {g}")
            for m in TABLE:
                tr = [ps(DF, "job1", prot, m, g, t).mean() for t in range(lastT[prot] + 1)]; f_ = ps(DF, "job1", prot, m, g)
                print(f"   {m:24s} " + " ".join(f"{x:6.2f}" for x in tr) + f" | {f_.mean():6.2f}±{f_.std(ddof=1):.2f}")
        d = {g: (ps(DF, "job1", prot, "L-dedup", g) - ps(DF, "job1", prot, "L-cl", g)).mean() for g in GR}
        RES.setdefault("L-dedup_minus_L-cl_old_val", {})[prot] = d; print("   L-dedup - L-cl (last task): " + " ".join(f"{g}:{v:+.3f}" for g, v in d.items()))
# ---------- unused val, final state ----------
with guard("job1_unused_val"):
    U = sorted(glob.glob(f"{INPUT}/**/feats_{BACKBONE}/val_lscore.npy", recursive=True)); UD = os.path.dirname(U[0])
    KEYS = json.load(open(KJ[0]))["keys"]; MU = np.load(f"{UD}/meta.npz"); Lu = MU["val_labels"].astype(bool); Au = MU["val_maxarea"]; LGu = MU["val_largest_cls"]
    Xu = torch.tensor(np.concatenate([np.load(f"{UD}/val_cls.npy"), np.load(f"{UD}/val_meanpatch.npy")], 1), dtype=torch.float64, device=dv)
    LSu = np.load(f"{UD}/val_lscore.npy", mmap_mode="r"); print("unused val:", Lu.shape, "from", UD)
    gp = lambda g: ((Xu - torch.tensor(g["mu"], device=dv)) @ torch.tensor(g["W"], device=dv) + torch.tensor(g["yb"], device=dv)).cpu().numpy()
    allc = list(range(Lu.shape[1])); rows_all = np.ones(len(Lu), bool); UR = []
    for (prot, seed), R in R_.items():
        M = R["main"]; Zm = M["tasks"][-1]["zstats"]; b0 = M["tasks"][0]["b"]
        Gn, Gd = gp(M["final_G"]["naive"]), gp(M["final_G"]["dedup"]); M_ = {"G-naive": Gn, "G-dedup": Gd}
        if f"{prot}|main|{seed}" in KEYS:   # L-cl scores on the unused val exist only for protocols NB7 scored (patches of the unused val are not stored)
            Lsc = np.asarray(LSu[KEYS.index(f"{prot}|main|{seed}")], dtype=np.float32)
            M_.update({"L-cl": Lsc, "U4-cl[G-naive]": np.maximum(z(Gn, Zm["naive"]), z(Lsc, Zm["L"]) + b0["naive"]), "U4-cl[G-dedup]": np.maximum(z(Gd, Zm["dedup"]), z(Lsc, Zm["L"]) + b0["dedup"])})
        if prot in MISS:
            M_["A one-shot: G"] = gp(FS6[f"A|{seed}"]["G"]["oracle"]); M_["B oracle: G"] = gp(R["oracle"]["final_G"]["oracle"])
        for name, s in M_.items():
            for g, m in ev(s.astype(np.float32), Lu, Au, LGu, allc, rows_all).items(): UR.append({"protocol": prot, "method": name, "seed": seed, "group": g, "mAP": m})
    N7 = sorted(glob.glob(f"{INPUT}/**/nb7_{BACKBONE}_unused_val_per_seed.csv", recursive=True)); n7 = pd.read_csv(N7[0])
    n7 = n7[n7.method.isin(["A one-shot: G", "A one-shot: U4", "B oracle: G", "B oracle: U4", "G-naive", "U4-cl[G-naive]", "L-cl"])]
    UD_ = pd.DataFrame(UR)
    mm = UD_.merge(n7[["protocol", "method", "seed", "group", "mAP"]], on=["protocol", "method", "seed", "group"], suffixes=("", "_nb7"))
    RES["check_reproduces_NB7_unused_max_abs"] = float((mm.mAP - mm.mAP_nb7).abs().max()); print("G-naive/L-cl/U4-cl[G-naive] vs NB7 (unused val, max |diff|):", RES["check_reproduces_NB7_unused_max_abs"])
    UD_ = pd.concat([UD_, n7[n7.method.str.startswith(("A ", "B "))][["protocol", "method", "seed", "group", "mAP"]]], ignore_index=True)
    UD_.to_csv(f"{WORK}/dd_{BACKBONE}_unused_val_per_seed.csv", index=False)
    up = lambda prot, m, g: UD_[(UD_.protocol == prot) & (UD_.method == m) & (UD_.group == g)].sort_values("seed")["mAP"].to_numpy()
    for prot in PROTS:
        print(f"\n===== JOB 1 {prot}: unused val ({len(Lu)} images), final state, mean ± SD over seeds")
        for m in ["G-naive", "G-dedup", "L-cl", "U4-cl[G-naive]", "U4-cl[G-dedup]", "A one-shot: G", "A one-shot: U4", "B oracle: G", "B oracle: U4"]:
            if len(up(prot, m, "all")): print(f"   {m:24s} " + " ".join(f"{g}:{up(prot, m, g).mean():6.2f}±{up(prot, m, g).std(ddof=1):.2f}" for g in GR))
        if prot in MISS: print("   (NB7 did not score this protocol: L-cl and U4 on the unused val need its patches, not stored -> G heads only)")
    if BACKBONE == "dino" and "B40-C10" in PROTS:   # predictions D1-D3 (fixed before running), DINOv2-B, B40-C10, unused val
        P = "B40-C10"; d1 = {g: float((up(P, "G-dedup", g) - up(P, "A one-shot: G", g)).mean()) for g in ["area_small", "area_medium", "area_large"]}
        d2 = float((up(P, "U4-cl[G-dedup]", "all") - up(P, "A one-shot: U4", "all")).mean())
        d3 = {g: float((up(P, "U4-cl[G-dedup]", g) - up(P, "G-dedup", g)).mean()) for g in ["area_medium", "all", "area_large"]}; th3 = {"area_medium": 4.0, "all": 1.8, "area_large": -0.5}
        RES["D1"] = {"diff": d1, "pass": all(abs(v) <= 0.1 for v in d1.values())}; RES["D2"] = {"diff": d2, "pass": abs(d2) <= 0.3}
        RES["D3"] = {"diff": d3, "thr": th3, "pass": all(d3[g] >= th3[g] for g in th3)}
        print(f"\nD1 G-dedup - A:G (|.| <= 0.1 every size group): " + " ".join(f"{g}:{v:+.3f}" for g, v in d1.items()) + f" -> {'ĐÚNG' if RES['D1']['pass'] else 'SAI'}")
        print(f"D2 U4-cl[G-dedup] - A:U4, all (|.| <= 0.3): {d2:+.3f} -> {'ĐÚNG' if RES['D2']['pass'] else 'SAI'}")
        print(f"D3 U4-cl[G-dedup] - G-dedup: " + " ".join(f"{g}:{v:+.2f} (>= {th3[g]:+.1f})" for g, v in d3.items()) + f" -> {'ĐÚNG' if RES['D3']['pass'] else 'SAI'}")
    print("note: L-cl uses global patch statistics WITH repeated counting (each task adds all its images); L-dedup counts each image once."
          " L-dedup on the unused val would need its patches (not stored) -> L-dedup reported on the old val only.")
# ---------- JOB 2: protocol without repeated images (DINOv2-B) ----------
if globals().get("RUN_JOB2", False):
    with guard("job2_workers"):
        run_jobs([(p, i % 2, {"norep": True}, "nr") for i, p in enumerate(PROTS)])
    with guard("job2_report"):
        R2 = []
        for prot in PROTS:
            for seed in SEEDS:
                R = pickle.load(open(f"{WORK}/_nr_{prot}_seed{seed}.pkl", "rb"))
                if seed == SEEDS[0]: RES.setdefault("job2_assign_counts", {})[prot] = R["assign_counts"]; print(prot, "images per task (no repeats):", R["assign_counts"])
                R2 += old_val_rows(R["main"]["tasks"], "job2", prot, seed, extra_ref=R["oracle"]["tasks"])
        D2_ = pd.DataFrame(R2); D2_.to_csv(f"{WORK}/nr_{BACKBONE}_old_val_per_task_per_seed.csv", index=False)
        for prot in PROTS:
            print(f"\n===== JOB 2 {prot}: each image in ONE task (seed 0); old val (KRT), last task, mean ± SD over holdout seeds")
            for m in ["G-naive", "L-cl", "U4-cl[G-naive]", "ref: G", "ref: L", "ref: U4"]:
                print(f"   {m:18s} " + " ".join(f"{g}:{ps(D2_, 'job2', prot, m, g).mean():6.2f}±{ps(D2_, 'job2', prot, m, g).std(ddof=1):.2f}" for g in GR))
            print("   loss vs full-label reference on the same assignment (ref - head), last task:")
            for h, rf in [("G-naive", "ref: G"), ("L-cl", "ref: L"), ("U4-cl[G-naive]", "ref: U4")]:
                d = {g: ps(D2_, "job2", prot, rf, g) - ps(D2_, "job2", prot, h, g) for g in GR}
                RES.setdefault("job2_loss", {})[f"{prot}|{h}"] = {g: [float(x.mean()), float(x.std(ddof=1))] for g, x in d.items()}
                print(f"     {h:16s} " + " ".join(f"{g}:{x.mean():+.2f}±{x.std(ddof=1):.2f}" for g, x in d.items()))
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
