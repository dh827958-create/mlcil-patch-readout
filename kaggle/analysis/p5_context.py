"""RUN 6 P5 (CPU, stored scores only): which negatives does the linear probe remove compared with the ridge?
usage: python p5_context.py <repo root> <scratch with g72k npz + nb7 meta + train json> <out md part> <out json>
Context classes from TRAINING labels only (72k): lift(c, c') = P(c, c') / (P(c) P(c')), c' with >= 50 co-occurring images; top 3 = context, top 10 = extended."""
import sys, json, math, numpy as np, pandas as pd
sys.path.insert(0, f"{sys.argv[1]}/kaggle/nb2/src"); from c2_lib import ap_per_class
root, scr, out_md, out_js = sys.argv[1:5]
L = dict(np.load(f"{root}/data/full_coco_lists.npz")); C = 80; names = list(L["class_names"])
Yall = np.unpackbits(L["train_labels_packed"], axis=1)[:, :C].astype(bool); row = {int(i): r for r, i in enumerate(L["train_ids"])}
Ytr = Yall[[row[int(i)] for i in L["full_train_ids"]]]; N = len(Ytr)
P1 = Ytr.mean(0); CO = Ytr.T.astype(np.int64) @ Ytr.astype(np.int64); LIFT = (CO / N) / np.outer(P1, P1)
CTX3, CTX10 = {}, {}
for c in range(C):
    cand = [c2 for c2 in range(C) if c2 != c and CO[c, c2] >= 50]; cand.sort(key=lambda c2: -LIFT[c, c2])
    CTX3[c], CTX10[c] = cand[:3], cand[:10]
GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
def groups(Y, A, big):
    neg = ~Y; return {"area_small": neg | (Y & (A < 32 ** 2)), "area_medium": neg | (Y & (A >= 32 ** 2) & (A < 96 ** 2)), "area_large": neg | (Y & (A >= 96 ** 2)),
                      "not_largest": neg | (Y & (big[:, None] != np.arange(C)[None])), "all": None}
def evaluate(s, Y, M): return {g: float(np.nanmean(ap_per_class(s, Y, M[g])) * 100) for g in GR}
def meta_from_json(js, ids):
    J = json.load(open(js)); cats = sorted(J["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: i for i, c_ in enumerate(cats)}; rr = {int(i): r for r, i in enumerate(ids)}
    Y = np.zeros((len(ids), C), bool); A = np.zeros((len(ids), C), np.float32); big = np.full(len(ids), -1); best = np.full(len(ids), -1.0)
    for a in J["annotations"]:
        r = rr.get(a["image_id"])
        if r is None or a["iscrowd"]: continue
        c_ = cid[a["category_id"]]; Y[r, c_] = True; A[r, c_] = max(A[r, c_], a["area"])
        if a["area"] > best[r]: best[r] = a["area"]; big[r] = c_
    return Y, A, big
def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    allv = np.r_[pos, neg]; rk = pd.Series(allv).rank().to_numpy(); return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
RES = {"context": {names[c]: {"top3": [names[x] for x in CTX3[c]], "top10": [names[x] for x in CTX10[c]]} for c in range(C)}}; MD = ["## P5: linear probe hơn ridge ở loại ảnh âm nào?", ""]
for bk, nm in [("dino", "DINOv2-B"), ("dinov3b", "DINOv3-B")]:
    g = np.load(f"{scr}/{bk}/run6_g72k_{bk}_scores.npz"); lp = np.load(f"{root}/kaggle/run5/out/mlcil-run5-{bk}/run5_{bk}_lpg_scores.npz")
    full = pd.read_csv(f"{root}/kaggle/full/out/mlcil-full-full-{bk}-merge/full_{bk}_final.csv"); t16 = np.load(f"{root}/kaggle/full/out/mlcil-full-full-{bk}-merge/full_{bk}_testc_scores.npz")
    MU = np.load(f"{scr}/{bk}/nb7/feats_{bk}/meta.npz"); assert (np.sort(MU["val_image_id"]) == g["val_unused_ids"]).all()
    o = np.argsort(MU["val_image_id"]); Yv, Av, Bv = MU["val_labels"].astype(bool)[o], MU["val_maxarea"][o], MU["val_largest_cls"].astype(int)[o]
    Yt, At, Bt = meta_from_json(f"{scr}/instances_train2014.json", g["testc_ids"])
    assert (lp["val_unused_ids"] == g["val_unused_ids"]).all() and (lp["testc_ids"] == g["testc_ids"]).all()
    SETS = {"val_unused": (Yv, groups(Yv, Av, Bv), g["val_unused_G"], lp["val_unused_LP_G"]), "testc": (Yt, groups(Yt, At, Bt), g["testc_G"], lp["testc_LP_G"])}
    # mandatory checks (a) unused val G vs the full-run table, (b) test-C G vs the stored fp16 scores and table
    ck = {}
    for s in SETS:
        Y, M, G, _ = SETS[s]; e = evaluate(G, Y, M); ref = {gg: float(full[(full.set == s) & (full.method == "nonCL|(2)") & (full.group == gg)]["mAP"].iloc[0]) for gg in GR}
        ck[f"{s}_mAP_max_abs_vs_full_run"] = max(abs(e[gg] - ref[gg]) for gg in GR); ck[f"{s}_mAP_all"] = [e["all"], ref["all"]]
    s16 = t16["nonCL__(2)"]; d = np.abs(SETS["testc"][2].astype(np.float64) - s16.astype(np.float64)); ulp = np.spacing(np.abs(s16)).astype(np.float64)
    ck["testc_scores_max_abs_vs_fp16"] = float(d.max()); ck["share_fp16_equal"] = float((SETS["testc"][2].astype(np.float16) == s16).mean())
    ck["half_ulp_criterion_n_over"] = int((d > ulp / 2).sum()); ck["half_ulp_criterion_max_excess"] = float((d - ulp / 2).max()); ck["half_ulp_criterion_pass"] = bool((d <= ulp / 2).all())
    ck["one_ulp_criterion_pass"] = bool((d <= ulp).all()); ck["one_ulp_criterion_n_over"] = int((d > ulp).sum()); ck["one_ulp_max_steps"] = int(np.abs(np.round((SETS["testc"][2].astype(np.float16).astype(np.float64) - s16.astype(np.float64)) / ulp)).max())
    ck["half_ulp_plus_1e-5_pass"] = bool((d <= ulp / 2 + 1e-5).all()); ck["max_abs_excess_over_half_ulp"] = float((d - ulp / 2).max()); ck["n_elements"] = int(d.size)
    ok = ck["val_unused_mAP_max_abs_vs_full_run"] < 0.01 and ck["testc_mAP_max_abs_vs_full_run"] < 0.01 and ck["half_ulp_plus_1e-5_pass"]   # final criterion accepted by the user
    print(bk, "checks", ck, "->", "OK" if ok else "FAILED"); RES.setdefault(bk, {})["checks"] = ck; RES[bk]["checks_pass"] = ok
    if not ok: raise SystemExit(f"{bk}: recomputed G scores do not match: stop")
    for s, (Y, M, G, P) in SETS.items():
        rows = []
        for c in range(C):
            pos = Y[:, c]
            if pos.sum() < 30 or len(CTX3[c]) < 3: continue
            negm = ~pos; bc = negm & Y[:, CTX3[c]].any(1); easy = negm & ~Y[:, CTX10[c]].any(1); r_ = {"class": names[c], "n_pos": int(pos.sum()), "n_bc": int(bc.sum()), "n_easy": int(easy.sum()), "share_bc_in_neg": float(bc.sum() / negm.sum())}
            for mn, S in [("G", G[:, c]), ("LP-G", P[:, c])]:
                ps = np.sort(S[pos])[::-1]; thr = ps[math.ceil(0.8 * len(ps)) - 1]; fp = negm & (S >= thr); fpbc = fp & bc
                r_[f"FP_{mn}"] = int(fp.sum()); r_[f"FPbc_{mn}"] = int(fpbc.sum()); r_[f"f_{mn}"] = float(fpbc.sum() / fp.sum()) if fp.sum() else float("nan")
                r_[f"r_{mn}"] = float((S[bc].mean() - S[easy].mean()) / (S[pos].mean() - S[easy].mean())); r_[f"auc_bc_{mn}"] = auroc(S[pos], S[bc]); r_[f"auc_easy_{mn}"] = auroc(S[pos], S[easy])
            rows.append(r_)
        T = pd.DataFrame(rows); q = lambda x: [float(np.nanpercentile(x, 25)), float(np.nanmedian(x)), float(np.nanpercentile(x, 75))]
        R = {"n_classes": len(T), **{f"{k}_{m}": q(T[f"{k}_{m}"]) for k in ["f", "r", "auc_bc", "auc_easy"] for m in ["G", "LP-G"]}, "share_bc_in_neg": q(T.share_bc_in_neg),
             "n_f_LP_lt_G": int((T["f_LP-G"] < T["f_G"]).sum()), "n_r_LP_lt_G": int((T["r_LP-G"] < T["r_G"]).sum()),
             "FP_G": int(T.FP_G.sum()), "FPbc_G": int(T.FPbc_G.sum()), "FP_LP": int(T["FP_LP-G"].sum()), "FPbc_LP": int(T["FPbc_LP-G"].sum())}
        dFP, dbc = R["FP_G"] - R["FP_LP"], R["FPbc_G"] - R["FPbc_LP"]; R["share_bc_in_removed_FP"] = dbc / dFP if dFP else float("nan"); R["share_bc_in_FP_G"] = R["FPbc_G"] / R["FP_G"]
        nC = R["n_classes"]; R["R1"] = R["n_f_LP_lt_G"] >= 0.7 * nC; R["R2"] = R["n_r_LP_lt_G"] >= 0.7 * nC; R["R3"] = bool(dFP > 0 and R["share_bc_in_removed_FP"] > R["share_bc_in_FP_G"])
        R["reject"] = R["n_f_LP_lt_G"] < 0.5 * nC and R["n_r_LP_lt_G"] < 0.5 * nC; RES[bk][s] = R; T.to_csv(out_js.replace(".json", f"_{bk}_{s}.csv"), index=False); RES[bk][f"table_{s}"] = T.to_dict("records")
        print(bk, s, {k: v for k, v in R.items() if k in ["n_classes", "n_f_LP_lt_G", "n_r_LP_lt_G", "share_bc_in_removed_FP", "share_bc_in_FP_G", "R1", "R2", "R3", "reject"]})
json.dump(RES, open(out_js, "w"), indent=1, default=float); print("written", out_js)
