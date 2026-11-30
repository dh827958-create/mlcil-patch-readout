import pickle, pandas as pd
# k, eps, lambda (relative r) per seed from NB4, fixed over every task
FJ = sorted(glob.glob(f"{INPUT}/**/frozen_{BACKBONE}/frozen.json", recursive=True)); assert FJ, "NB4 frozen.json not found"
NB4P = json.load(open(FJ[0]))["params"]; PARAMS = {str(s): {k: NB4P[str(s)][k] for k in ["L_k", "L_eps", "G_lam"]} for s in SEEDS}
RES["params_from_nb4"] = PARAMS; print("params from NB4:", PARAMS)
NB4CSV = sorted(glob.glob(f"{INPUT}/**/nb4_{BACKBONE}_groups.csv", recursive=True))
CFGW = dict(SEEDS=SEEDS, HOLDOUT_FRAC=HOLDOUT_FRAC, PROTOCOLS=PROTOCOLS, PL_GRID=PL_GRID, B_GRID=B_GRID, TOPK=TOPK)
JOBS = [(p, i % 2, i == 0) for i, p in enumerate(PROTOCOLS)]   # (protocol, gpu, also compute reference A = one-shot, NB4 split)
with guard("workers"):
    procs = []
    for prot, g, one in JOBS:
        job = dict(protocol=prot, feats=FEATS, dryrun=DRYRUN, cfg=CFGW, params=PARAMS, oneshot=one, out=f"{WORK}/_cl_{prot}")
        jf = f"{WORK}/_job_{prot}.json"; json.dump(job, open(jf, "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, f"{WORK}/worker_cl.py", jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(r == 0 for r in rcs), f"worker rc {rcs}"
assert "workers" not in FAILED, "workers failed: stop"

dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
Lv = META["val_labels"].astype(bool); AREA = META["val_maxarea"]; LARG = META["val_largest_cls"]; NC = Lv.shape[1]
GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
def group_masks(cols):
    pos = Lv[:, cols]; neg = ~pos; a = AREA[:, cols]
    return {"area_small": neg | (pos & (a < 32 ** 2)), "area_medium": neg | (pos & (a >= 32 ** 2) & (a < 96 ** 2)),
            "area_large": neg | (pos & (a >= 96 ** 2)), "not_largest": neg | (pos & (LARG[:, None] != np.array(cols)[None])), "all": np.ones_like(pos)}
def ap_masked(s, y, v):
    """per-class AP on GPU; entries with v=False are dropped (positives outside the group); NaN without positives/negatives."""
    s = torch.tensor(s, dtype=torch.float32, device=dv); y = torch.tensor(y, device=dv); v = torch.tensor(v, device=dv)
    o = torch.argsort(-s, dim=0, stable=True); y = torch.gather(y, 0, o); v = torch.gather(v, 0, o); yv = (y & v).float()
    prec = yv.cumsum(0) / v.float().cumsum(0).clamp(min=1); npos = yv.sum(0); nval = v.float().sum(0)
    ap = (prec * yv).sum(0) / npos.clamp(min=1); ap[(npos == 0) | (npos == nval)] = float("nan"); return ap.cpu().numpy()
def eval_cols(s, cols, rows):
    m = group_masks(cols); return {g: (float(np.nanmean(ap := ap_masked(s[rows][:, cols], Lv[rows][:, cols], m[g][rows])) * 100), int((~np.isnan(ap)).sum())) for g in GR}
z = lambda x, st: (x - np.array(st[0])) / np.array(st[1])
GN = {"naive": "G-naive", "pl0.7": "G-pl-0.7", "plT": "G-pl-tuned"}      # G-pl = "kiểu L3A" (no weighted analytic classifier)
def methods_main(TR, t, intro):
    rec = TR[t]; V = {k: v.astype(np.float32) for k, v in rec["val"].items()}; Zm = rec["zstats"]
    def frz(key):
        mu = np.zeros(NC); sd = np.ones(NC)
        for c, it in intro.items():
            if it <= t: mu[c] = TR[it]["zstats"][key][0][c]; sd[c] = TR[it]["zstats"][key][1][c]
        return mu, sd
    M_ = {"L-cl": V["L"]}
    for v, n in GN.items(): M_[n] = V[v]
    for v, n in GN.items():
        M_[f"U4-cl[{n}]"] = np.maximum(z(V[v], Zm[v]), z(V["L"], Zm["L"]) + TR[0]["b"][v])            # N-main, b-main
    for v in ["pl0.7", "plT"]:
        M_[f"U4-cl[{GN[v]}|N-frz]"] = np.maximum(z(V[v], frz(v)), z(V["L"], frz("L")) + TR[0]["b"][v])
        M_[f"U4-cl[{GN[v]}|b-re]"] = np.maximum(z(V[v], Zm[v]), z(V["L"], Zm["L"]) + rec["b"][v])
    return M_, frz
def methods_ref(TR, t, tag):
    rec = TR[t]; V = {k: v.astype(np.float32) for k, v in rec["val"].items()}; Zm = rec["zstats"]
    return {f"{tag}: G": V["oracle"], f"{tag}: L": V["L"], f"{tag}: U4": np.maximum(z(V["oracle"], Zm["oracle"]), z(V["L"], Zm["L"]) + TR[0]["b"]["oracle"])}
ROWS, FINAL, ORDER, ZD, THR = [], {}, {}, [], {}
with guard("evaluate"):
    ONE = {}
    for prot, _, one in JOBS:
        tasks = PROTOCOLS[prot]
        for seed in SEEDS:
            R = pickle.load(open(f"{WORK}/_cl_{prot}_seed{seed}.pkl", "rb"))
            if one: ONE[seed] = R["oneshot"]
            if "order_check_rel_err" in R: ORDER[prot] = R["order_check_rel_err"]
            THR[f"{prot}|{seed}"] = R["main"]["thr_tuned"]
            intro = {c: rec["t"] for rec in R["main"]["tasks"] for c in rec["classes"]}; learned = []
            for t, rec in enumerate(R["main"]["tasks"]):
                learned = learned + list(rec["classes"]); rows_krt = Lv[:, learned].any(1)
                M_, frz = methods_main(R["main"]["tasks"], t, intro)
                M_.update(methods_ref(R["oracle"]["tasks"], t, "B oracle"))
                for k_, d_ in rec["zdrift"].items(): ZD.append({"protocol": prot, "seed": seed, "task": t, "score": k_, **d_})
                for name, s in M_.items():
                    for ts, rows in [("KRT", rows_krt), ("all10k", np.ones(len(Lv), bool))]:
                        for g, (m, nc) in eval_cols(s, learned, rows).items():
                            ROWS.append({"protocol": prot, "method": name, "seed": seed, "task": t, "testset": ts, "group": g, "mAP": m, "n_classes": nc, "n_test_images": int(rows.sum())})
                FINAL_T = rec
            last = R["main"]["tasks"][-1]
            FINAL[f"{prot}|main|{seed}"] = {"G": R["main"]["final_G"], "WL": R["main"]["final_WL"], "zstats_main": last["zstats"],
                                            "zstats_frz": {k: [a.tolist() for a in frz(k)] for k in last["zstats"]}, "b_main": R["main"]["tasks"][0]["b"],
                                            "b_re": last["b"], "check500": R["main"]["check500"], "L_k": PARAMS[str(seed)]["L_k"]}
            lo = R["oracle"]["tasks"][-1]
            FINAL[f"{prot}|B|{seed}"] = {"G": R["oracle"]["final_G"], "WL": R["oracle"]["final_WL"], "zstats_main": lo["zstats"], "b_main": R["oracle"]["tasks"][0]["b"],
                                         "check500": R["oracle"]["check500"], "L_k": PARAMS[str(seed)]["L_k"]}
    # reference A (one-shot, NB4 split): same scores for every task, evaluated on each task's learned classes
    for prot in PROTOCOLS:
        learned = []
        for t, cls in enumerate(PROTOCOLS[prot]):
            learned = learned + list(cls); rows_krt = Lv[:, learned].any(1)
            for seed in SEEDS:
                for name, s in methods_ref(ONE[seed]["tasks"], 0, "A one-shot").items():
                    for ts, rows in [("KRT", rows_krt), ("all10k", np.ones(len(Lv), bool))]:
                        for g, (m, nc) in eval_cols(s, learned, rows).items():
                            ROWS.append({"protocol": prot, "method": name, "seed": seed, "task": t, "testset": ts, "group": g, "mAP": m, "n_classes": nc, "n_test_images": int(rows.sum())})
    for seed in SEEDS:
        lo = ONE[seed]["tasks"][-1]
        FINAL[f"A|{seed}"] = {"G": ONE[seed]["final_G"], "WL": ONE[seed]["final_WL"], "zstats_main": lo["zstats"], "b_main": lo["b"], "check500": ONE[seed]["check500"], "L_k": PARAMS[str(seed)]["L_k"]}
    RES["order_invariance_L_rel_err"] = ORDER; RES["thr_tuned"] = THR
    print("order invariance of L-cl (reversed task order, SAME multiset of each protocol; NOT vs reference A):", ORDER)
DF_ = pd.DataFrame(ROWS); DF_.to_csv(f"{WORK}/nb6_{BACKBONE}_per_task_per_seed.csv", index=False)
pd.DataFrame(ZD).to_csv(f"{WORK}/nb6_{BACKBONE}_zdrift.csv", index=False)
AG = DF_.groupby(["protocol", "method", "testset", "task", "group"])["mAP"].agg(["mean", "std"]).reset_index(); AG.to_csv(f"{WORK}/nb6_{BACKBONE}_trajectory.csv", index=False)
lastT = {p: len(PROTOCOLS[p]) - 1 for p in PROTOCOLS}
FIN = DF_[DF_.task == DF_.protocol.map(lastT)]
fin = FIN.groupby(["protocol", "method", "testset", "group"])["mAP"].agg(["mean", "std"]).reset_index()
avg = DF_.groupby(["protocol", "method", "testset", "group", "seed"])["mAP"].mean().reset_index().groupby(["protocol", "method", "testset", "group"])["mAP"].agg(["mean", "std"]).reset_index()
fin.to_csv(f"{WORK}/nb6_{BACKBONE}_final.csv", index=False); avg.to_csv(f"{WORK}/nb6_{BACKBONE}_avg_over_tasks.csv", index=False)
def ps(prot, m, g, ts="KRT", task=None):
    d = DF_[(DF_.protocol == prot) & (DF_.method == m) & (DF_.testset == ts) & (DF_.group == g) & (DF_.task == (lastT[prot] if task is None else task))].sort_values("seed")
    return d["mAP"].to_numpy()
REF = {"G-naive": "B oracle: G", "G-pl-0.7": "B oracle: G", "G-pl-tuned": "B oracle: G", "L-cl": "B oracle: L",
       "U4-cl[G-naive]": "B oracle: U4", "U4-cl[G-pl-0.7]": "B oracle: U4", "U4-cl[G-pl-tuned]": "B oracle: U4"}
with guard("report"):
    # reference A must reproduce NB4 at the last task (all 80 classes, all 10k images)
    if NB4CSV:
        nb4 = {(r["method"].split(" [")[0], r["group"]): float(r["mAP"]) for r in csv.DictReader(open(NB4CSV[0]))}
        err = {f"{a}|{g}": float(ps("B40-C10", a, g).mean() - nb4[(b, g)]) for a, b in [("A one-shot: G", "(2)"), ("A one-shot: L", "(4)"), ("A one-shot: U4", "U4_max_z_bias")] for g in GR}
        RES["refA_minus_NB4"] = err; print("reference A - NB4 (mAP points, should be ~0):", {k: round(v, 3) for k, v in err.items()})
    for prot in PROTOCOLS:
        print(f"\n===== {prot}{' (cấu hình suy ra)' if prot == 'B0-C10' else ''}: mAP after each task, KRT test set, mean over seeds (final ± SD | avg over tasks)")
        for g in GR:
            print(f"-- {g}")
            for m in sorted(DF_[DF_.protocol == prot].method.unique()):
                v = AG[(AG.protocol == prot) & (AG.method == m) & (AG.testset == "KRT") & (AG.group == g)].sort_values("task")["mean"]
                f_ = fin[(fin.protocol == prot) & (fin.method == m) & (fin.testset == "KRT") & (fin.group == g)].iloc[0]
                a_ = avg[(avg.protocol == prot) & (avg.method == m) & (avg.testset == "KRT") & (avg.group == g)].iloc[0]
                print(f"   {m:28s} " + " ".join(f"{x:6.2f}" for x in v) + f" | {f_['mean']:6.2f}±{f_['std']:.2f} | {a_['mean']:6.2f}±{a_['std']:.2f}")
        print(f"\n   decomposition at the last task (old val, KRT): A - B = duplicated images; B - continual = missing labels only")
        for head, A_, B_ in [("G", "A one-shot: G", "B oracle: G"), ("L", "A one-shot: L", "B oracle: L"), ("U4", "A one-shot: U4", "B oracle: U4")]:
            print(f"   {head}: A-B " + " ".join(f"{g}:{(ps(prot, A_, g) - ps(prot, B_, g)).mean():+.2f}" for g in GR))
        print("   loss due to continual = B - continual (last task):")
        for m, ref in REF.items():
            d = {g: ps(prot, ref, g) - ps(prot, m, g) for g in GR}
            RES.setdefault("loss_vs_B", {})[f"{prot}|{m}"] = {g: [float(x.mean()), float(x.std(ddof=1))] for g, x in d.items()}
            print(f"   {m:22s} " + " ".join(f"{g}:{x.mean():+.2f}±{x.std(ddof=1):.2f}" for g, x in d.items()))
        L_ = RES["loss_vs_B"]; p1 = {g: L_[f"{prot}|L-cl"][g][0] < L_[f"{prot}|G-naive"][g][0] for g in ["all", "area_small"]}
        RES.setdefault("P1", {})[prot] = {"pass": bool(all(p1.values())), "L-cl_loss": {g: L_[f"{prot}|L-cl"][g][0] for g in p1}, "G-naive_loss": {g: L_[f"{prot}|G-naive"][g][0] for g in p1}}
        print(f"   P1 [{prot}] L-cl loses less than G-naive vs reference B (all and small): {'ĐÚNG' if all(p1.values()) else 'SAI'}", RES["P1"][prot])
        for gp in ["G-pl-0.7", "G-pl-tuned"]:   # P2/P3 on the OLD val (information; the verdicts are taken on the unused val in NB7)
            dd = {g: (ps(prot, f"U4-cl[{gp}]", g) - ps(prot, gp, g)).mean() for g in GR}; d3 = {g: (ps(prot, "U4-cl[G-naive]", g) - ps(prot, gp, g)).mean() for g in GR}
            print(f"   (old val, info) U4-cl[{gp}] - {gp}: " + " ".join(f"{g}:{v:+.2f}" for g, v in dd.items()) + f" | U4-cl[G-naive] - {gp}: " + " ".join(f"{g}:{v:+.2f}" for g, v in d3.items()))
    zd = pd.DataFrame(ZD).groupby(["protocol", "score"])[["mean_shift_in_sd", "sd_ratio_minus1"]].agg(["mean", "max"]); RES["zdrift"] = json.loads(zd.to_json())
    print("\ntwo-stage approximation: z statistics of the final models vs those used (holdout of each task):\n", zd.round(4))
FD = f"{WORK}/cl_frozen_{BACKBONE}"; os.makedirs(FD, exist_ok=True)
pickle.dump(FINAL, open(f"{FD}/final_state.pkl", "wb"))
json.dump({"backbone": BACKBONE, "seeds": SEEDS, "protocols": list(PROTOCOLS), "params": PARAMS, "keys": list(FINAL)}, open(f"{FD}/final_state.json", "w"), indent=1)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
