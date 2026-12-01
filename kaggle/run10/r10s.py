# RUN 10 add-on: S = z(G) + alpha z(L[V3 RP 8192]) at 9k and 18k (no backbone run). Holdout scores of G and L[RP 8192] were not stored by RUN 10, so they
# are recomputed here exactly as RUN 10 (same fit / holdout rows, the lambda / eps / k RUN 10 selected), z statistics from them, alpha on the holdout
# (A_GRID); test-C S from the stored RUN 10 test-C scores of G and L[RP 8192]. Checks: recomputed holdout mAP of G and L equal RUN 10's.
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read(); exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("results_run10_{KIND}_", "results_run10_s_"))
loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in ("a", "b")}; RES["S"] = {}
for lv, segs, jn in (("9k", ["a"], "a9"), ("18k", ["a", "b"], "l18")):
    with guard(f"S_{lv}"):
        t = time.time(); ST = Store([(loc[s_], s_) for s_ in segs]); Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; Yh = Y[Hh].astype(np.uint8)
        J = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run10_{jn}_{BACKBONE}.json", recursive=True))[0]))["levels"][lv]; sel = J["selected"]
        Z = np.load(sorted(glob.glob(f"{INPUT}/**/run10_{lv}_{BACKBONE}_testc_scores.npz", recursive=True))[0]); assert (Z["ids"] == TC).all()
        X = np.concatenate([ST.cls, ST.mp], 1).astype(np.float32); Yf = Y.astype(np.float32); fg, sg = ridge_sel(X[F], Yf[F], X[Hh], Yh, X[F], Yf[F], grid=[sel["G"]["r_lam"]]); HG = fg(X[Hh])
        S_ = l_stats(ST, F, Y); nP = float(S_["nP"]); cn = S_["cn"].clamp(min=1); mh = S_["sh"] / nP; Sh = S_["shh"] / nP - torch.outer(mh, mh); dif = S_["cph"] / (NPI * cn)[:, None] - mh[None]; del S_
        e, k = sel["L[V3-8192]"]["eps"], sel["L[V3-8192]"]["k"]; ie = EPSG.index(e); W = lw(Sh, dif)[:, ie * C:(ie + 1) * C]; del Sh; gc.collect()
        sc = score_heads(ST, Hh, {f"rp{D3}": (W, None, None)}); HL = sc[(f"rp{D3}", int(k))][:, :C].astype(np.float64)
        ck = {"G_hold_mAP_here_minus_run10": mAP(HG, Yh) - sel["G"]["hold_mAP"], "L_hold_mAP_here_minus_run10": mAP(HL, Yh) - sel["L[V3-8192]"]["hold_mAP"]}
        g_ = {x: mAP(zz(HG, zs(HG)) + x * zz(HL, zs(HL)), Yh) for x in A_GRID}; a_ = max(g_, key=g_.get)
        St = zz(Z["G"].astype(np.float64), zs(HG)) + a_ * zz(Z["L[V3-8192]"].astype(np.float64), zs(HL))
        RES["S"][lv] = {"alpha": a_, "hold_mAP": g_[a_], "checks": ck, "testc": tab(St, EV["testc"]), "seconds": round(time.time() - t, 1)}; print(lv, RES["S"][lv], flush=True)
        np.savez_compressed(f"{WORK}/run10s_{lv}_{BACKBONE}_testc_S.npz", ids=TC, S=St.astype(np.float32)); del ST; gc.collect(); torch.cuda.empty_cache() if dv.type == "cuda" else None; save10()
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"])
