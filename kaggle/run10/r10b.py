# RUN 10 B: S and U4 with G-RP(20000) (Run 7 recipe) and the current patch head L (PCA-256), COCO 72k; test-C and unused val, five groups.
# G-RP(20000) refitted from the stored [CLS, mean patch] features exactly as Run 7 A (same R, lambda on the fixed holdout, refit on 72k); z, b, alpha from
# the holdout as the full run (z of G-RP from its fit-only holdout scores, z of L from the NB4 holdout scores). No backbone run. Numbers only.
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r7.py").read(); exec(_s[:_s.index("LEVELS = {8:")])
RES["run"] = "10B"; RES["B"] = {}
def save10b(): json.dump(RES, open(f"{WORK}/results_run10_b_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save10b; D20 = DS[2]
with guard("B"):
    t = time.time(); MOD, SEL, ZS = run_noncl("one|hold", "one|nonhold", "72k"); HS = dict(LAST_HS); H72 = LAST_H; F72 = np.where(~HOLD)[0]
    R = rp_mat(D20); dt = torch.float64 if D20 <= 10000 else torch.float32; sf = Acc(D20, dt).add(F72, R).get(); sh = Acc(D20, dt).add(H72, R).get(); m, rb, hm, hz = select(sf, sh, H72, R, "B"); del sf, sh   # accumulator precision as Run 7
    zg, zl, bRP, aRP = unions(hz, HS["4"], YALL[H72].astype(np.uint8)); RES["B"]["selected"] = {f"G-RP({D20})_lambda": rb, "hold_mAP": hm, "U4_b": bRP, "S_alpha": aRP, "G_lambda": SEL["2_cls+meanpatch"]["r_lam"],
                                                                                    "L_eps": SEL["4"]["r_eps"], "L_k": SEL["4"]["k"], "S_alpha_full_run": SEL["S_alpha"], "U4_b_full_run": SEL["U4_b"]}
    for s in XEV:
        nc = noncl_scores(MOD, SEL, ZS, s); g = predict(m, XEV[s], R); zr = (g - zg[0]) / zg[1]; zL = (nc["(4)"] - zl[0]) / zl[1]
        d = {"G": nc["(2)"], f"G-RP({D20})": g, "L": nc["(4)"], "S": nc["S"], "U4": nc["U4"], f"S[RP{D20}]": zr + aRP * zL, f"U4[RP{D20}]": np.maximum(zr, zL + bRP)}
        RES["B"][s] = {k: tab(v, EV[s]) for k, v in d.items()}
        for k, v in RES["B"][s].items(): print(f"[B {s}] {k:14s} " + " ".join(f"{g_}:{v[g_]:6.2f}" for g_ in GR), flush=True)
    J7 = sorted(glob.glob(f"{INPUT}/**/results_run7_{BACKBONE}.json", recursive=True))
    if J7: r7 = json.load(open(J7[0]))["A"]["testc"][f"G-RP({D20})"]; RES["checks"]["G-RP20000_vs_run7_testc_max_abs"] = max(abs(RES["B"]["testc"][f"G-RP({D20})"][g_] - r7[g_]) for g_ in GR); print("vs Run 7:", RES["checks"]["G-RP20000_vs_run7_testc_max_abs"])
    RES["B"]["seconds"] = round(time.time() - t, 1); RES["B"]["memory"] = mem()
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10b(); print("status", RES["status"])
