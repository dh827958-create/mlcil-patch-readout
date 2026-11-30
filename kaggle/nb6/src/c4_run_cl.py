import pickle
# k, eps, lambda (relative r) per seed from NB4, fixed over every task
FJ = sorted(glob.glob(f"{INPUT}/**/frozen_{BACKBONE}/frozen.json", recursive=True)); assert FJ, "NB4 frozen.json not found"
NB4P = json.load(open(FJ[0]))["params"]; PARAMS = {str(s): {k: NB4P[str(s)][k] for k in ["L_k", "L_eps", "G_lam"]} for s in SEEDS}
RES["params_from_nb4"] = PARAMS; print("params from NB4:", PARAMS)
NB4CSV = sorted(glob.glob(f"{INPUT}/**/nb4_{BACKBONE}_groups.csv", recursive=True))
CFGW = dict(SEEDS=SEEDS, HOLDOUT_FRAC=HOLDOUT_FRAC, PROTOCOLS=PROTOCOLS, PL_THRESHOLDS=PL_THRESHOLDS, B_GRID=B_GRID, TOPK=TOPK)
JOBS = [("B40-C10", 0, True), ("B0-C10", 1, False)]          # (protocol, gpu, also run the full-label oracle reference)
with guard("workers"):
    procs = []
    for prot, g, orc in JOBS:
        job = dict(protocol=prot, feats=FEATS, dryrun=DRYRUN, cfg=CFGW, params=PARAMS, oracle=orc, out=f"{WORK}/_cl_{prot}")
        jf = f"{WORK}/_job_{prot}.json"; json.dump(job, open(jf, "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, f"{WORK}/worker_cl.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"worker rc {rcs}"
assert "workers" not in FAILED, "workers failed: stop"

dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
Lv = META["val_labels"].astype(bool); AREA = META["val_maxarea"]; LARG = META["val_largest_cls"]
def group_masks(cols):
    """masks (N x |cols|) of VALID entries per group for the learned columns (same definitions as before)."""
    pos = Lv[:, cols]; neg = ~pos; a = AREA[:, cols]
    return {"area_small": neg | (pos & (a < 32 ** 2)), "area_medium": neg | (pos & (a >= 32 ** 2) & (a < 96 ** 2)),
            "area_large": neg | (pos & (a >= 96 ** 2)), "not_largest": neg | (pos & (LARG[:, None] != np.array(cols)[None])), "all": np.ones_like(pos)}
def ap_masked(s, y, v):
    """per-class AP on GPU; entries with v=False are dropped. NaN if no positive / no negative remains."""
    s = torch.tensor(s, dtype=torch.float32, device=dv); y = torch.tensor(y, device=dv); v = torch.tensor(v, device=dv)
    o = torch.argsort(-s, dim=0, stable=True); y = torch.gather(y, 0, o); v = torch.gather(v, 0, o); yv = (y & v).float()
    prec = yv.cumsum(0) / v.float().cumsum(0).clamp(min=1); npos = yv.sum(0); nval = v.float().sum(0)
    ap = (prec * yv).sum(0) / npos.clamp(min=1); ap[(npos == 0) | (npos == nval)] = float("nan"); return ap.cpu().numpy()
GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
def eval_cols(s, cols, rows):
    """mAP per group on the learned columns; rows: boolean mask of the test images."""
    m = group_masks(cols); out = {}
    for g in GR:
        ap = ap_masked(s[rows][:, cols], Lv[rows][:, cols], m[g][rows]); out[g] = (float(np.nanmean(ap) * 100), int((~np.isnan(ap)).sum()))
    return out
z = lambda x, st: (x - np.array(st[0])) / np.array(st[1])
ROWS = []; FINAL = {}; ORDER = {}
with guard("evaluate"):
    for prot, _, orc in JOBS:
        tasks = PROTOCOLS[prot]
        for seed in SEEDS:
            R = pickle.load(open(f"{WORK}/_cl_{prot}_seed{seed}.pkl", "rb"))
            if "order_check_rel_err" in R: ORDER[prot] = R["order_check_rel_err"]
            for run in ["main"] + (["oracle"] if orc else []):
                TR = R[run]["tasks"]; pl0 = f"pl{PL_THRESHOLDS[0]}"; learned = []
                intro = {}                                                       # class -> task index that introduced it
                for rec in TR:
                    for c in rec["classes"]: intro[c] = rec["t"]
                for rec in TR:
                    t = rec["t"]; learned = learned + list(rec["classes"]); V = {k: v.astype(np.float32) for k, v in rec["val"].items()}
                    Zm = rec["zstats"]
                    frz = lambda key: [np.array([TR[intro[c]]["zstats"][key][0][c] if c in intro and intro[c] <= t else 0 for c in range(Lv.shape[1])]),
                                       np.array([TR[intro[c]]["zstats"][key][1][c] if c in intro and intro[c] <= t else 1 for c in range(Lv.shape[1])])]
                    M_ = {}
                    if run == "main":
                        M_["G-naive"] = V["naive"]; M_["L-cl"] = V["L"]
                        for thr in PL_THRESHOLDS: M_[f"G-pl@{thr}"] = V[f"pl{thr}"]
                        b0 = lambda v: TR[0]["b"][v]
                        for thr in PL_THRESHOLDS:
                            v = f"pl{thr}"; tag = "" if thr == PL_THRESHOLDS[0] else f"@{thr}"
                            M_[f"U4-cl{tag}"] = np.maximum(z(V[v], Zm[v]), z(V["L"], Zm["L"]) + b0(v))                     # main: N-main, b-main
                        M_["U4-cl[G-naive]"] = np.maximum(z(V["naive"], Zm["naive"]), z(V["L"], Zm["L"]) + b0("naive"))
                        M_["U4-cl[N-frz]"] = np.maximum(z(V[pl0], frz(pl0)), z(V["L"], frz("L")) + b0(pl0))
                        M_["U4-cl[b-re]"] = np.maximum(z(V[pl0], Zm[pl0]), z(V["L"], Zm["L"]) + rec["b"][pl0])
                    else:
                        M_["oracle G"] = V["oracle"]; M_["oracle L"] = V["L"]
                        M_["oracle U4"] = np.maximum(z(V["oracle"], Zm["oracle"]), z(V["L"], Zm["L"]) + TR[0]["b"]["oracle"])
                    rows_krt = Lv[:, learned].any(1); rows_all = np.ones(len(Lv), bool)
                    for name, s in M_.items():
                        for ts, rows in [("KRT", rows_krt), ("all10k", rows_all)]:
                            for g, (m, nc) in eval_cols(s, learned, rows).items():
                                ROWS.append({"protocol": prot, "method": name, "seed": seed, "task": t, "testset": ts, "group": g, "mAP": m, "n_classes": nc,
                                             "n_test_images": int(rows.sum())})
                # frozen final state for the unused-val scoring (NB7)
                last = TR[-1]
                FINAL[(prot, run, seed)] = {"WL": R[run]["final_WL"], "G": R[run]["final_G"], "zstats_main": last["zstats"],
                                            "zstats_frz": {k: frz(k) for k in last["zstats"]}, "b_main": TR[0]["b"], "b_re": last["b"], "L_k": PARAMS[str(seed)]["L_k"]}
    RES["order_invariance_L_rel_err"] = ORDER; print("order invariance of L-cl (max rel. error of final L weights):", ORDER)
import pandas as pd
DF_ = pd.DataFrame(ROWS); DF_.to_csv(f"{WORK}/nb6_{BACKBONE}_per_task_per_seed.csv", index=False)
AG = DF_.groupby(["protocol", "method", "testset", "task", "group"])["mAP"].agg(["mean", "std"]).reset_index(); AG.to_csv(f"{WORK}/nb6_{BACKBONE}_trajectory.csv", index=False)
# final and average over tasks (per seed, then mean +- sd over seeds)
lastT = {p: len(PROTOCOLS[p]) - 1 for p in PROTOCOLS}
fin = DF_[DF_.apply(lambda r: r.task == lastT[r.protocol], axis=1)].groupby(["protocol", "method", "testset", "group"])["mAP"].agg(["mean", "std"]).reset_index()
avg = DF_.groupby(["protocol", "method", "testset", "group", "seed"])["mAP"].mean().reset_index().groupby(["protocol", "method", "testset", "group"])["mAP"].agg(["mean", "std"]).reset_index()
fin.to_csv(f"{WORK}/nb6_{BACKBONE}_final.csv", index=False); avg.to_csv(f"{WORK}/nb6_{BACKBONE}_avg_over_tasks.csv", index=False)
# one-shot reference (NB4, same algorithm, all labels, old val 10k) and loss due to continual
ONE = {}
if NB4CSV:
    for r in csv.DictReader(open(NB4CSV[0])): ONE[(r["method"].split(" [")[0], r["group"])] = float(r["mAP"])
REFMAP = {"G-naive": "(2)", "L-cl": "(4)", "U4-cl": "U4_max_z_bias", "U4-cl[G-naive]": "U4_max_z_bias"}
for thr in PL_THRESHOLDS: REFMAP[f"G-pl@{thr}"] = "(2)"
LOSS = {}
with guard("report"):
    for prot in PROTOCOLS:
        print(f"\n===== {prot}{' (DERIVED setting)' if prot == 'B0-C10' else ''}: mAP after each task (KRT test set; mean over seeds)")
        meths = [m for m in DF_[DF_.protocol == prot].method.unique()]
        for g in GR:
            print(f"-- {g}")
            for m in meths:
                v = AG[(AG.protocol == prot) & (AG.method == m) & (AG.testset == "KRT") & (AG.group == g)].sort_values("task")
                f_ = fin[(fin.protocol == prot) & (fin.method == m) & (fin.testset == "KRT") & (fin.group == g)]; a_ = avg[(avg.protocol == prot) & (avg.method == m) & (avg.testset == "KRT") & (avg.group == g)]
                print(f"   {m:18s} " + " ".join(f"{x:6.2f}" for x in v["mean"]) + f" | final {f_['mean'].iloc[0]:6.2f}±{f_['std'].iloc[0]:.2f}  avg {a_['mean'].iloc[0]:6.2f}±{a_['std'].iloc[0]:.2f}")
        print(f"\n   loss due to continual = one-shot (NB4, old val) - continual final (old val, all 80 classes, all 10k images):")
        for m, ref in REFMAP.items():
            if (ref, "all") not in ONE: continue
            LOSS[(prot, m)] = {g: ONE[(ref, g)] - fin[(fin.protocol == prot) & (fin.method == m) & (fin.testset == "KRT") & (fin.group == g)]["mean"].iloc[0] for g in GR}
            print(f"   {m:18s} (ref {ref:14s}) " + " ".join(f"{g}:{LOSS[(prot, m)][g]:+.2f}" for g in GR))
        if (prot, "L-cl") in LOSS and (prot, "G-naive") in LOSS:
            p1 = {g: LOSS[(prot, "L-cl")][g] < LOSS[(prot, "G-naive")][g] for g in ["all", "area_small"]}
            RES.setdefault("P1", {})[prot] = {"pass": bool(all(p1.values())), "detail": {g: [LOSS[(prot, 'L-cl')][g], LOSS[(prot, 'G-naive')][g]] for g in p1}}
            print(f"   P1 [{prot}] L-cl loses less than G-naive (all and small): {'ĐÚNG' if all(p1.values()) else 'SAI'} {RES['P1'][prot]['detail']}")
    RES["loss"] = {f"{p}|{m}": v for (p, m), v in LOSS.items()}
FD = f"{WORK}/cl_frozen_{BACKBONE}"; os.makedirs(FD, exist_ok=True)
pickle.dump({f"{p}|{r}|{s}": v for (p, r, s), v in FINAL.items()}, open(f"{FD}/final_state.pkl", "wb"))
json.dump({"backbone": BACKBONE, "seeds": SEEDS, "protocols": list(PROTOCOLS), "pl_thresholds": PL_THRESHOLDS, "params": PARAMS}, open(f"{FD}/final_state.json", "w"), indent=1)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
