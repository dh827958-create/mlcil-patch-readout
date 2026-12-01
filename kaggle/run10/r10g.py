# Single-class gap, part 2 (18k level, saved RUN 10 patches, no backbone for learning). L[RP 8192] with S_T, mu, eps, k of RUN 10 unchanged; only the
# class mean changes: L-all (all images containing c), L-single (1-class images containing c), L-multi (images with >= 2 classes containing c),
# L-2proto = max(z(L-single), z(L-multi)) with per-class z statistics from the holdout. Classes with < 20 single-class learning images keep L-all.
# Also L-all with k = 3 vs k = 1. Test-C by a backbone pass (as RUN 10). No refit on the holdout.
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("r10_worker.py", "r10g_worker.py").replace("results_run10_{KIND}_", "results_gap1_"))
RES["run"] = "gap1-part2"; cuda = dv.type == "cuda"
loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in ("a", "b")}; ST = Store([(loc["a"], "a"), (loc["b"], "b")])
J10 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run10_l18_{BACKBONE}.json", recursive=True))[0]))["levels"]["18k"]; sel = J10["selected"]["L[V3-8192]"]; eps, K_ = sel["eps"], int(sel["k"])
Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; Yh = Y[Hh].astype(np.uint8); ncl = Y.sum(1)
MIN1 = 20 if not DRYRUN else 1; n1 = (Y[F] & (ncl[F] == 1)[:, None]).sum(0); ELIG = np.where(n1 >= MIN1)[0]; RES["selected_run10"] = sel; RES["n_single_class_fit_images_per_class"] = n1.tolist(); RES["eligible_classes"] = ELIG.tolist()
print("eligible classes", len(ELIG), flush=True); save10()
with guard("stats"):   # one pass over the fit images: Gram, mean, and the per-image sums of ReLU(p R) for the class means
    t = time.time(); R = rp(D3, dv); z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dv); A = {"nP": 0.0, "s": z(D3), "S": z(D3, D3)}; HS = np.zeros((len(F), D3), np.float32)
    for b0 in range(0, len(F), 32):
        js = F[b0:b0 + 32]; p = torch.from_numpy(ST.patches(js)).to(dv).float(); b = len(js); X = p.reshape(-1, DM); h = torch.relu(X @ R); hs = h.view(b, NPI, D3).sum(1)
        A["nP"] += X.shape[0]; A["s"] += hs.double().sum(0); A["S"] += (h.T @ h).double(); HS[b0:b0 + b] = hs.cpu().numpy(); del h, X, p
    RES["seconds_stats"] = round(time.time() - t, 1)
with guard("solve"):
    nP = A["nP"]; mu = A["s"] / nP; S = A["S"] / nP - torch.outer(mu, mu); d = S.shape[0]; Lc = torch.linalg.cholesky(S + eps * torch.trace(S) / d * torch.eye(d, dtype=S.dtype, device=dv)); del A, S
    YF = Y[F]; one = (ncl[F] == 1); W = {}
    for v, m in (("L-all", np.ones(len(F), bool)), ("L-single", one), ("L-multi", ~one)):
        Ym = (YF & m[:, None]).astype(np.float64); cps = torch.tensor(Ym.T @ HS.astype(np.float64), device=dv); cn = torch.tensor(Ym.sum(0), device=dv).clamp(min=1)
        dif = cps / (NPI * cn)[:, None] - mu[None]; W[v] = torch.cholesky_solve(dif.T.contiguous(), Lc)
    for v in ("L-single", "L-multi"):
        mask = torch.zeros(C, dtype=torch.bool, device=dv); mask[torch.tensor(ELIG, device=dv)] = True; W[v] = torch.where(mask[None], W[v], W["L-all"])
    cs = lambda a, b: (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0)); ca_s, ca_m = cs(W["L-all"], W["L-single"]).cpu().numpy(), cs(W["L-all"], W["L-multi"]).cpu().numpy()
    RES["cosine"] = {"cos_all_single": {int(c): float(ca_s[c]) for c in ELIG}, "cos_all_multi": {int(c): float(ca_m[c]) for c in ELIG}}
    fr = float(np.mean(ca_m[ELIG] > ca_s[ELIG])); RES["cosine"]["share_multi_gt_single"] = fr; RES["cosine"]["median"] = {"all_single": float(np.median(ca_s[ELIG])), "all_multi": float(np.median(ca_m[ELIG]))}
    print("cosine", RES["cosine"]["median"], fr, flush=True); del Lc, HS; gc.collect()
    Wcat = torch.cat([W[v] for v in ("L-all", "L-single", "L-multi")], 1).float(); np.save(f"{WORK}/_g_W.npy", Wcat.cpu().numpy())
with guard("holdout"):
    hk = {1: [], 3: []}
    for b0 in range(0, len(Hh), 32):
        p = torch.from_numpy(ST.patches(Hh[b0:b0 + 32])).to(dv).float(); top = (torch.relu(p @ R) @ Wcat).topk(3, dim=1).values; hk[1].append(top[:, 0].cpu().numpy()); hk[3].append(top.mean(1).cpu().numpy())
    HO = {k: np.concatenate(v).astype(np.float64) for k, v in hk.items()}
    RES["checks"]["L-all_hold_mAP_k_selected_here_minus_run10"] = mAP(HO[K_][:, :C], Yh) - sel["hold_mAP"]; print("check", RES["checks"], flush=True)
with guard("testc"):
    files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], W=f"{WORK}/_g_W.npy", D=D3) for g, c in enumerate(cut)}, "testcg")
    TO = {k: np.concatenate([np.load(f"{j['out']}_k{k}.npy") for j in js]).astype(np.float64) for k in (1, 3)}; RES["testc_pass"] = stt
with guard("report"):
    blk = lambda M, i: M[:, i * C:(i + 1) * C]; T = {v: blk(TO[K_], i) for i, v in enumerate(("L-all", "L-single", "L-multi"))}; H = {v: blk(HO[K_], i) for i, v in enumerate(("L-all", "L-single", "L-multi"))}
    zs_, zm_ = zs(H["L-single"]), zs(H["L-multi"]); za_ = zs(H["L-all"]); tp = np.maximum(zz(T["L-single"], zs_), zz(T["L-multi"], zm_)); el = np.zeros(C, bool); el[ELIG] = True
    T["L-2proto"] = np.where(el[None], tp, zz(T["L-all"], za_)); T["L-all k=1"] = blk(TO[1], 0); T["L-all k=3"] = blk(TO[3], 0)
    Yt_ = EV["testc"]["Y"]; nt = Yt_.sum(1); GRPS = {"1": nt == 1, "2": nt == 2, "3-4": (nt >= 3) & (nt <= 4), "5+": nt >= 5}
    def grp_map(s):
        out = {}
        for g_, m in GRPS.items():
            st = torch.tensor(np.asarray(s, np.float32), device=dv); yt = torch.tensor(Yt_, device=dv); v = torch.tensor((~Yt_) | (Yt_ & m[:, None]), device=dv)
            a, _ = ap_gpu(st, yt, v); out[g_] = float(a[~torch.isnan(a)].mean() * 100)
        out["all"] = tab(s, EV["testc"])["all"]; return out
    RES["mAP_by_count"] = {v: grp_map(s) for v, s in T.items()}
    for v, r in RES["mAP_by_count"].items(): print(f"{v:12s} " + " ".join(f"{g_}:{x:6.2f}" for g_, x in r.items()), flush=True)
    M_ = RES["mAP_by_count"]; RES["predictions"]["H1"] = {"diff": M_["L-single"]["1"] - M_["L-all"]["1"], "pass": M_["L-single"]["1"] - M_["L-all"]["1"] >= 2.0}
    RES["predictions"]["H2"] = {"share": fr, "pass": fr >= 0.7}
    d1, da = M_["L-2proto"]["1"] - M_["L-all"]["1"], M_["L-2proto"]["all"] - M_["L-all"]["all"]; RES["predictions"]["H3"] = {"diff_group1": d1, "diff_all": da, "pass": d1 >= 1.0 and da >= -0.3}
    RES["predictions"]["H5"] = {"diff": M_["L-all k=3"]["1"] - M_["L-all k=1"]["1"], "pass": M_["L-all k=3"]["1"] - M_["L-all k=1"]["1"] >= 1.0}
    for k in ("H1", "H2", "H3", "H5"): print(k, RES["predictions"][k], "->", "ĐÚNG" if RES["predictions"][k]["pass"] else "SAI", flush=True)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"])
