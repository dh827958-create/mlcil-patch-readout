# RUN 16 B: test of the assumption of Proposition 2 at the 9k level (stored RUN 10 patch tokens), RP 8192 space (seed 0), eps of RUN 10.
#  On the fitting images: per class c, "on-object" patches = patches whose centre (448x448 stretched image) lies inside a (non-crowd) COCO box of c;
#  m_c = mean of phi(p) over on-object patches, b_c = mean over the other patches of the images containing c, pi_c = on-object share of those patches;
#  w_c = S^-1 (mean of phi over the patches of the images containing c - mu) (the L head of RUN 10), w_c^obj = S^-1 (m_c - mu), w_c^ctx = S^-1 (b_c - mu),
#  S = covariance + eps tr/d I (the regularised matrix of the L head).
#  Report: decomposition check, S-cosine(w_c, w_c^obj), ||(1-pi) w^ctx||_S / ||pi w^obj||_S, Spearman(pi_c, cosine), test-C mAP with w^obj (eps on the holdout, max rule).
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("results_run10_{KIND}_", "results_run16b_").replace("r10_worker.py", "r15_worker.py"))
exec(open(f"{WORK}/r15_lib.py").read())
from scipy.stats import spearmanr
RES["run"] = "16B"; T16 = time.time(); cuda = dv.type == "cuda"; RES["checks"] = RES.get("checks", {}); RES["timings"] = {}; gj = lambda pat: sorted(glob.glob(f"{INPUT}/**/{pat}", recursive=True))
ST = Store([(os.path.dirname(gj("patch_a.npy")[0]), "a")]); Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; Yh = Y[Hh].astype(np.uint8)
J10 = json.load(open(gj(f"results_run10_a9_{BACKBONE}.json")[0]))["levels"]["9k"]; s10 = J10["selected"]["L[V3-8192]"]; E0 = s10["eps"]; K0 = int(s10["k"])
Z10 = np.load(gj(f"run10_9k_{BACKBONE}_testc_scores.npz")[0]); side = IMG_SIZE // PATCH; RES["n"] = {"fit": int(len(F)), "hold": int(len(Hh))}; RES["run10_eps_k"] = [E0, K0]
with guard("boxes"):
    Jc = json.load(open(gj("instances_train2014.json")[0])); cats = sorted(Jc["categories"], key=lambda c_: c_["name"]); cid = {c_["id"]: k for k, c_ in enumerate(cats)}; CN = [c_["name"] for c_ in cats]
    fit_ids = set(int(i) for i in TR[ST.rows[F]]); WH = {im["id"]: (im["width"], im["height"]) for im in Jc["images"] if im["id"] in fit_ids}; BX = {}
    for a in Jc["annotations"]:
        if a["image_id"] in fit_ids and not a["iscrowd"]: BX.setdefault(a["image_id"], {}).setdefault(cid[a["category_id"]], []).append(a["bbox"])
    del Jc; ctr = (np.arange(side) + 0.5) * (IMG_SIZE / side); cx, cy = np.meshgrid(ctr, ctr); cx, cy = cx.ravel(), cy.ravel()
    def objmask(iid):   # (C, NPI) bool: patch centre inside a box of class c
        M = np.zeros((C, side * side), bool); w_, h_ = WH[iid]
        for c_, bl in BX.get(iid, {}).items():
            for x, y, bw, bh in bl:
                x0, y0, x1, y1 = x * IMG_SIZE / w_, y * IMG_SIZE / h_, (x + bw) * IMG_SIZE / w_, (y + bh) * IMG_SIZE / h_; M[c_] |= (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
        return M
    MK = {int(TR[ST.rows[j]]): np.packbits(objmask(int(TR[ST.rows[j]])), axis=1) for j in F}; RES["n"]["fit_images_with_boxes"] = int(sum(1 for i in fit_ids if i in BX))
    lab_vs_box = np.array([[bool(np.unpackbits(MK[int(TR[ST.rows[j]])][c_])[:side * side].any()) for c_ in range(C)] for j in F[:2000]])
    RES["checks"]["labelled_class_without_onobject_patch_share_first2000"] = float((Y[F[:2000]] & ~lab_vs_box).sum() / max(1, Y[F[:2000]].sum()))
with guard("stats"):
    t = time.time(); parts = np.array_split(F, len(DEVS)); res = [None] * len(DEVS)
    def work(i):
        d = DEVS[i]; R = rps(D3, d, 0); z = lambda *s_: torch.zeros(*s_, dtype=torch.float64, device=d); a = {"nP": 0.0, "cn": z(C), "sh": z(D3), "shh": z(D3, D3), "cph": z(C, D3), "objs": z(C, D3), "objn": z(C)}
        for b0 in range(0, len(parts[i]), 32):
            js = parts[i][b0:b0 + 32]; p = torch.from_numpy(ST.patches(js)).to(d).float(); y = torch.tensor(Y[js], dtype=torch.float64, device=d); b = len(js); X = p.reshape(-1, DM)
            h = torch.relu(X @ R); hs = h.view(b, NPI, D3).sum(1).double(); a["nP"] += X.shape[0]; a["cn"] += y.sum(0); a["sh"] += hs.sum(0); a["shh"] += (h.T @ h).double(); a["cph"] += y.T @ hs
            Mb = torch.tensor(np.stack([np.unpackbits(MK[int(TR[ST.rows[j]])], axis=1)[:, :NPI] for j in js]), dtype=torch.float32, device=d) * y.float()[:, :, None]   # on-object masks of labelled classes
            a["objs"] += torch.bmm(Mb, h.view(b, NPI, D3)).sum(0).double(); a["objn"] += Mb.sum((0, 2)).double(); del h, X, p, Mb
        res[i] = a
    th = [threading.Thread(target=work, args=(i,)) for i in range(len(DEVS))]; [x.start() for x in th]; [x.join() for x in th]
    A_ = {k: sum((r[k].to(dv) if torch.is_tensor(r[k]) else r[k]) for r in res) for k in res[0]}; del res; RES["timings"]["stats_s"] = round(time.time() - t, 1)
with guard("decompose"):
    nP = float(A_["nP"]); mu = A_["sh"] / nP; S = A_["shh"] / nP - torch.outer(mu, mu); d = S.shape[0]; ntot = NPI * A_["cn"]
    def Se(e): return S + e * torch.trace(S) / d * torch.eye(d, dtype=S.dtype, device=dv)
    mall = A_["cph"] / ntot.clamp(min=1)[:, None]; mobj = A_["objs"] / A_["objn"].clamp(min=1)[:, None]; nctx = ntot - A_["objn"]; mctx = (A_["cph"] - A_["objs"]) / nctx.clamp(min=1)[:, None]
    pi = (A_["objn"] / ntot.clamp(min=1)); ok = (A_["objn"] > 0) & (nctx > 0) & (A_["cn"] > 0); S0 = Se(E0)
    W, Wo, Wc = (torch.linalg.solve(S0, (m - mu[None]).T) for m in (mall, mobj, mctx))   # (D3, C)
    rec = pi[None] * Wo + (1 - pi)[None] * Wc; rel = ((W - rec).norm(dim=0) / W.norm(dim=0).clamp(min=1e-30))[ok]
    ip = lambda u, v: (u * (S0 @ v)).sum(0); cosS = ip(W, Wo) / torch.sqrt(ip(W, W) * ip(Wo, Wo)); nr = torch.sqrt(ip((1 - pi)[None] * Wc, (1 - pi)[None] * Wc)) / torch.sqrt(ip(pi[None] * Wo, pi[None] * Wo))
    okn = ok.cpu().numpy(); cs = cosS.cpu().numpy(); pn = pi.cpu().numpy(); rn = nr.cpu().numpy(); q = lambda v: [float(np.percentile(v, x)) for x in (25, 50, 75)]
    sp = spearmanr(pn[okn], cs[okn]); low = [c_ for c_ in np.argsort(np.where(okn, cs, np.inf)) if okn[c_]][:5]
    RES["prop2"] = {"n_classes": int(okn.sum()), "decomposition_max_rel_err": float(rel.max()), "cos_S_quartiles": q(cs[okn]), "cos_S_lowest5": [{"class": CN[c_], "cos": float(cs[c_]), "pi": float(pn[c_])} for c_ in low],
                    "norm_ratio_quartiles": q(rn[okn]), "spearman_pi_cos": {"rho": float(sp.correlation if hasattr(sp, "correlation") else sp[0]), "p": float(sp.pvalue if hasattr(sp, "pvalue") else sp[1])},
                    "pi_quartiles": q(pn[okn]), "per_class": {CN[c_]: {"pi": float(pn[c_]), "cos_S": float(cs[c_]), "norm_ratio": float(rn[c_])} for c_ in range(C) if okn[c_]}}
    print("prop2", {k: v for k, v in RES["prop2"].items() if k != "per_class"}, flush=True)
    WOG = torch.cat([torch.linalg.solve(Se(e), (mobj - mu[None]).T) for e in EPSG], 1).float(); del S0; gc.collect(); save10()
with guard("holdout"):
    t = time.time(); sc = score_rp(ST, Hh, {0: WOG}); scw = score_rp(ST, Hh, {0: W.float()}); cand = {e: mAP(sc[(0, 1)][:, i * C:(i + 1) * C], Yh) for i, e in enumerate(EPSG)}; eo = max(cand, key=cand.get); io = EPSG.index(eo)
    RES["selected_obj"] = {"eps": eo, "k": 1, "hold_mAP": cand[eo], "eps_at_grid_edge": eo in (EPSG[0], EPSG[-1]), "grid": {str(k): v for k, v in cand.items()}}
    RES["checks"]["w_hold_mAP_minus_run10"] = mAP(scw[(0, K0)], Yh) - s10["hold_mAP"]; WO = WOG[:, io * C:(io + 1) * C]; RES["timings"]["holdout_s"] = round(time.time() - t, 1); save10()
with guard("testc"):
    t = time.time(); np.savez(f"{WORK}/_r16b_heads.npz", **{f"W_rp{D3}s0": torch.cat([W.float(), WO], 1).cpu().numpy()}); files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r16b_heads.npz", pre=[f"rp{D3}s0"], ap=None) for g, c in enumerate(cut)}, "testc")
    cat = lambda nm: np.concatenate([np.load(f"{j['out']}_{nm}.npy") for j in js]); RES["pass_testc"] = {"seconds": round(time.time() - t, 1), "workers": stt}
    TW = cat(f"rp{D3}s0_k{K0}")[:, :C].astype(np.float64); TO = cat(f"rp{D3}s0_k1")[:, C:].astype(np.float64)
    RES["checks"]["w_testc_maxabs_minus_run10"] = float(np.abs(TW - Z10["L[V3-8192]"]).max())
    T_ = {"w": TW, "w_obj": TO}; RES["testc"] = {m: tab(v, EV["testc"]) for m, v in T_.items()}; RES["ci"] = boot(T_, EV["testc"], [("w_obj", "w")])
    dd = {g: RES["testc"]["w_obj"][g] - RES["testc"]["w"][g] for g in GR}; c_ = RES["prop2"]["cos_S_quartiles"][1]
    RES["predictions"] = {"P1": {"median_cos": c_, "pass": bool(c_ >= 0.70)}, "P2": {"rho": RES["prop2"]["spearman_pi_cos"]["rho"], "pass": bool(RES["prop2"]["spearman_pi_cos"]["rho"] > 0)},
                          "P3": {"diff_all": dd["all"], "pass": bool(-1.0 <= dd["all"] <= 2.0)}, "P4": {"diff_small": dd["area_small"], "pass": bool(dd["area_small"] >= 1.0)}}
    for k, v in RES["predictions"].items(): print(k, v, "->", "ĐÚNG" if v["pass"] else "SAI", flush=True)
    np.savez_compressed(f"{WORK}/run16b_9k_{BACKBONE}_testc_scores.npz", ids=TC, **{m: v.astype(np.float32) for m, v in T_.items()})
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["gpu_max_alloc_GB"] = max(torch.cuda.max_memory_allocated(d_) for d_ in DEVS) / 1e9 if cuda else 0
RES["seconds_run16b"] = round(time.time() - T16, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"])
