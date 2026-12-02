# RUN 18: box-free refinement of the positive patch set of the L[RP 8192] head (COCO 9k, stored RUN 10 patch tokens, RP 8192 seed 0, eps / k of RUN 10).
#  Round 0 (RUN 10 head): S_T, mu over every patch of the fit images, mu_c+ over every patch of the positive images of c, w_c^(0) = (S_T + eps)^-1 (mu_c+ - mu)
#  (eps scaled by tr / d, as in the L head). Round r >= 1: per class c and positive image i, score the patches with a direction, keep the top rho share of the
#  image's patches, mu_c+(rho) = mean of phi over the kept patches (pooled over the positive images), w_c^(r) = (S_T + eps)^-1 (mu_c+(rho) - mu); S_T, mu, eps fixed.
#  Scoring direction: G (global) round 1 w^(0), round 2 w^(1)(rho). L (task-local, B0-C10 tasks of RUN 12): for c in task t, (S_t + eps_t)^-1 (mu_c+(.) - mu_t), S_t, mu_t
#  over the patches of every fit image with >= 1 class of t (eps_t = eps tr(S_t) / d); round 2 uses the local direction of the round-1 mean. Final solve global.
#  L also solved "incrementally" (dedup statistics added task by task, B0-C10 order) for the check against the one-shot solve.
#  Grid rho in {5, 10, 25, 50} % x rounds {1, 2}; selection per version on the holdout (mAP of the patch head alone, k of RUN 10). Box-based w^obj of RUN 16 B
#  recomputed in the same statistics pass (non-crowd boxes, patch centres on the 448 image; eps chosen on the holdout as RUN 16 B, max rule k = 1).
#  Ridge G (RUN 10 lambda) recomputed for its holdout scores. Scores of every head on the holdout (stored patches) and on test-C (one backbone pass) are saved;
#  unions, groups, bootstrap and predictions are computed on CPU (r18_report.py) with the stored 9k LP-G / AP scores of RUN 16.
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("results_run10_{KIND}_", "results_run18_").replace("r10_worker.py", "r15_worker.py"))
exec(open(f"{WORK}/r15_lib.py").read())
RES["run"] = 18; T18 = time.time(); cuda = dv.type == "cuda"; RES["checks"] = RES.get("checks", {}); RES["timings"] = {}; gj = lambda pat: sorted(glob.glob(f"{INPUT}/**/{pat}", recursive=True))
ST = Store([(os.path.dirname(gj("patch_a.npy")[0]), "a")]); Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]; Yh = Y[Hh].astype(np.uint8)
J10 = json.load(open(gj(f"results_run10_a9_{BACKBONE}.json")[0]))["levels"]["9k"]; s10 = J10["selected"]["L[V3-8192]"]; E0 = s10["eps"]; K0 = int(s10["k"]); sG = J10["selected"]["G"]
Z10 = np.load(gj(f"run10_9k_{BACKBONE}_testc_scores.npz")[0]); assert (Z10["ids"] == TC).all(); side = IMG_SIZE // PATCH
RHO = [0.05, 0.10, 0.25, 0.50]; KR = {r: max(1, int(round(r * NPI))) for r in RHO}; ROUNDS = [1, 2]; VERS = ["G", "L"]
RES.update({"n": {"fit": int(len(F)), "hold": int(len(Hh)), "testc": int(len(TC)), "patches_per_image": int(NPI)}, "run10_eps_k": [E0, K0], "run10_G": sG, "rho": RHO, "kept_per_image": {str(r): k for r, k in KR.items()}})
# ---- B0-C10 tasks on the fit images (RUN 12 code) ----
PN = "B0-C10"; FIRST = L[f"full_first_{PN}"][ST.rows]; TASKS = [{"cls": list(cls), "rep": F[Y[F][:, cls].any(1)], "ded": F[FIRST[F] == t]} for t, cls in enumerate(PROT[PN])]; NT = len(TASKS)
assert sum(len(x["ded"]) for x in TASKS) == len(F) and len(np.unique(np.concatenate([x["ded"] for x in TASKS]))) == len(F)
TOF = np.full(C, -1)
for t, x in enumerate(TASKS): TOF[x["cls"]] = t
assert (TOF >= 0).all(); REP = np.zeros((len(ST.rows), NT), bool); DED = np.zeros((len(ST.rows), NT), bool)
for t, x in enumerate(TASKS): REP[x["rep"], t] = True; DED[x["ded"], t] = True
RES["tasks"] = [{"classes": x["cls"], "n_rep": int(len(x["rep"])), "n_ded": int(len(x["ded"]))} for x in TASKS]; print(RES["n"], RES["tasks"], flush=True); save10()
# ---- boxes (RUN 16 B code) ----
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
    MK = {int(TR[ST.rows[j]]): np.packbits(objmask(int(TR[ST.rows[j]])), axis=1) for j in F}
def merge(res, cpu=()):   # workers hand over CPU copies of their sums (see tocpu); summed on the CPU, then moved to GPU 0 except the keys in cpu
    out = {}
    for k in res[0]:
        v = sum(r[k] for r in res); out[k] = v.to(dv) if torch.is_tensor(v) and not k.startswith(tuple(cpu)) else v
        for r in res: r[k] = None
    return out
def tocpu(a, d):   # inside a worker thread: wait for its device, copy its sums to the CPU (no cross-GPU copies, no empty_cache while threads run)
    if cuda: torch.cuda.synchronize(d)
    out = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in a.items()}; a.clear(); return out
# ================= pass 0: statistics (global, per-task rep, per-task dedup, box means) =================
with guard("stats"):
    t0 = time.time(); parts = np.array_split(F, len(DEVS)); res = [None] * len(DEVS)
    def work(i):
        d = DEVS[i]; R = rps(D3, d, 0); z = lambda *s_: torch.zeros(*s_, dtype=torch.float64, device=d)
        a = {"nP": 0.0, "cn": z(C), "sh": z(D3), "shh": z(D3, D3), "cph": z(C, D3), "objs": z(C, D3), "objn": z(C), "dss": z(D3, D3)}
        for t in range(NT): a.update({f"rn{t}": 0.0, f"rs{t}": z(D3), f"rss{t}": z(D3, D3), f"dn{t}": 0.0, f"ds{t}": z(D3)})
        for b0 in range(0, len(parts[i]), 32):
            js = parts[i][b0:b0 + 32]; p = torch.from_numpy(ST.patches(js)).to(d).float(); y = torch.tensor(Y[js], dtype=torch.float64, device=d); b = len(js); X = p.reshape(-1, DM)
            h = torch.relu(X @ R); hv = h.view(b, NPI, D3); hs = hv.sum(1).double(); a["nP"] += X.shape[0]; a["cn"] += y.sum(0); a["sh"] += hs.sum(0); a["shh"] += (h.T @ h).double(); a["cph"] += y.T @ hs
            Mb = torch.tensor(np.stack([np.unpackbits(MK[int(TR[ST.rows[j]])], axis=1)[:, :NPI] for j in js]), dtype=torch.float32, device=d) * y.float()[:, :, None]
            a["objs"] += torch.bmm(Mb, hv).sum(0).double(); a["objn"] += Mb.sum((0, 2)).double(); del Mb
            for t in range(NT):
                for key, MM in (("r", REP), ("d", DED)):
                    m = MM[js, t]
                    if m.any():
                        mt = torch.tensor(m, device=d); hm_ = hv[mt].reshape(-1, D3); a[f"{key}n{t}"] += hm_.shape[0]; a[f"{key}s{t}"] += hs[mt].sum(0)
                        a[f"rss{t}" if key == "r" else "dss"] += (hm_.T @ hm_).double(); del hm_   # dedup: task blocks added one by one into one accumulator (GPU memory)
            del h, hv, X, p
        res[i] = tocpu(a, d)
    th = [threading.Thread(target=work, args=(i,)) for i in range(len(DEVS))]; [x.start() for x in th]; [x.join() for x in th]
    assert all(r is not None for r in res), "stats worker failed"
    A_ = merge(res, cpu=("rss",)); del res; RES["timings"]["stats_s"] = round(time.time() - t0, 1); print("stats", RES["timings"]["stats_s"], flush=True)   # task covariances kept on the CPU
# ================= round 0, local statistics, w^obj, cosines =================
nP = float(A_["nP"]); mu = A_["sh"] / nP; d_ = D3
def reg(S, e): return S + e * torch.trace(S) / S.shape[0] * torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
class Fac:   # LU factor once, many right-hand sides (same algorithm as torch.linalg.solve)
    def __init__(s, A): s.LU, s.piv = torch.linalg.lu_factor(A)
    def __call__(s, B): return torch.linalg.lu_solve(s.LU, s.piv, B)
with guard("round0"):
    S = A_.pop("shh") / nP - torch.outer(mu, mu); S0 = reg(S, E0); ntot = NPI * A_["cn"]; mall = A_["cph"] / ntot.clamp(min=1)[:, None]
    F0 = Fac(S0); W0 = F0((mall - mu[None]).T)                                                    # (D3, C) RUN 10 head
    mobj = A_["objs"] / A_["objn"].clamp(min=1)[:, None]; nctx = ntot - A_["objn"]; OK = ((A_["objn"] > 0) & (nctx > 0) & (A_["cn"] > 0)).cpu().numpy()
    Wo = F0((mobj - mu[None]).T); WOG = torch.cat([torch.linalg.solve(reg(S, e), (mobj - mu[None]).T) for e in EPSG], 1)
    # incremental (dedup statistics added task by task in B0-C10 order) for version L
    nPi = 0.0; si = torch.zeros(D3, dtype=torch.float64, device=dv)
    for t in range(NT): nPi += float(A_[f"dn{t}"]); si += A_[f"ds{t}"]
    mui = si / nPi; Si0 = reg(A_.pop("dss") / nPi - torch.outer(mui, mui), E0); Fi = Fac(Si0)
    RES["checks"]["incremental_stats_vs_oneshot"] = {"nP_diff": nPi - nP, "S_max_rel": float((Si0 - S0).abs().max() / S0.abs().max()), "mu_max_rel": float((mui - mu).abs().max() / mu.abs().max())}; del Si0
    ip = lambda u, v: (u * (S0 @ v)).sum(0); cosS = lambda W_: (ip(W_, Wo) / torch.sqrt(ip(W_, W_) * ip(Wo, Wo))).cpu().numpy()
    def local_dirs(M):   # (D3, C): for c in task t, (S_t + eps_t)^-1 (M_c - mu_t)
        U = torch.zeros(D3, C, dtype=torch.float64, device=dv)
        for t, x in enumerate(TASKS):
            n_ = float(A_[f"rn{t}"]); m_ = A_[f"rs{t}"] / n_; St = A_[f"rss{t}"].to(dv) / n_ - torch.outer(m_, m_); St = reg(St, E0); U[:, x["cls"]] = torch.linalg.solve(St, (M[x["cls"]] - m_[None]).T); del St
            if cuda: torch.cuda.empty_cache()
        return U
    U0 = local_dirs(mall); RES["timings"]["round0_s"] = round(time.time() - t0, 1)
    print("round 0 done; incremental stats check", RES["checks"]["incremental_stats_vs_oneshot"], flush=True); save10()
# ================= rounds 1, 2: positive means over the top-rho patches =================
def refine_pass(DIRS):
    """DIRS: list of (name, rho, D3 x C direction). Returns {name: (sum of phi over kept patches (C, D3), kept count (C,))} over the fit images, labelled classes."""
    parts = np.array_split(F, len(DEVS)); res = [None] * len(DEVS); Dm = torch.cat([D_ for _, _, D_ in DIRS], 1).float()
    def work(i):
        d = DEVS[i]; R = rps(D3, d, 0); Dd = Dm.to(d); z = lambda *s_: torch.zeros(*s_, dtype=torch.float64, device=d); a = {}
        for nm, _, _ in DIRS: a[f"s|{nm}"] = z(C, D3); a[f"n|{nm}"] = z(C)
        for b0 in range(0, len(parts[i]), 32):
            js = parts[i][b0:b0 + 32]; p = torch.from_numpy(ST.patches(js)).to(d).float(); y = torch.tensor(Y[js], dtype=torch.float32, device=d); b = len(js)
            hv = torch.relu(p.reshape(-1, DM) @ R).view(b, NPI, D3); sc = hv @ Dd                                  # (b, NPI, C * len(DIRS))
            for j, (nm, rho, _) in enumerate(DIRS):
                top = sc[:, :, j * C:(j + 1) * C].topk(KR[rho], dim=1).indices                                       # (b, k, C)
                M = torch.zeros(b, C, NPI, device=d); M.scatter_(2, top.permute(0, 2, 1), 1.0); M *= y[:, :, None]
                a[f"s|{nm}"] += torch.bmm(M, hv).sum(0).double(); a[f"n|{nm}"] += M.sum((0, 2)).double(); del M, top
            del hv, sc, p
        res[i] = tocpu(a, d)
    th = [threading.Thread(target=work, args=(i,)) for i in range(len(DEVS))]; [x.start() for x in th]; [x.join() for x in th]
    assert all(r is not None for r in res), "refine worker failed"
    A2 = merge(res); return {nm: (A2[f"s|{nm}"], A2[f"n|{nm}"]) for nm, _, _ in DIRS}
HEADS = {"w": W0}; KEPT = {}; LOC = {}
with guard("rounds"):
    t1 = time.time(); prev = {("G", 0): W0, ("L", 0): U0}
    for r in ROUNDS:
        DIRS = [(f"{v} r{r} rho{rho}", rho, prev[(v, 0)] if r == 1 else prev[(v, rho)]) for v in VERS for rho in RHO]
        out = refine_pass(DIRS); nxt = {}
        for v in VERS:
            for rho in RHO:
                nm = f"{v} r{r} rho{rho}"; s_, n_ = out[nm]; Mp = s_ / n_.clamp(min=1)[:, None]; KEPT[nm] = n_.cpu().numpy()
                HEADS[nm] = F0((Mp - mu[None]).T)
                if v == "L": HEADS[f"Linc r{r} rho{rho}"] = Fi((Mp - mui[None]).T)
                if r < ROUNDS[-1]: nxt[(v, rho)] = local_dirs(Mp) if v == "L" else HEADS[nm]
        prev = nxt; RES["timings"][f"round{r}_s"] = round(time.time() - t1, 1); print(f"round {r} done", RES["timings"][f"round{r}_s"], flush=True); save10()
    del prev, nxt, out, Fi
    for t in range(NT): A_[f"rss{t}"] = None
    gc.collect(); torch.cuda.empty_cache() if cuda else None
with guard("cosines"):
    COS = {nm: cosS(W_) for nm, W_ in HEADS.items() if not nm.startswith("Linc")}; COS["w_obj"] = cosS(Wo)
    RES["cos_S_median"] = {nm: float(np.median(v[OK])) for nm, v in COS.items()}; RES["cos_S_quartiles"] = {nm: [float(np.percentile(v[OK], q)) for q in (25, 50, 75)] for nm, v in COS.items()}
    RES["n_classes_cos"] = int(OK.sum()); RES["pi_c"] = (A_["objn"] / ntot.clamp(min=1)).cpu().numpy().tolist()
    RES["kept_patches_per_class_mean"] = {nm: float(v.mean()) for nm, v in KEPT.items()}; RES["positive_images_per_class_mean"] = float(A_["cn"].mean())
    RES["checks"]["kept_equals_k_times_positives"] = {nm: float(np.abs(v - KR[float(nm.split("rho")[1])] * A_["cn"].cpu().numpy()).max()) for nm, v in KEPT.items()}
    print("cosine medians", {k: round(v, 3) for k, v in RES["cos_S_median"].items()}, flush=True); save10()
# ================= holdout: every head (k of RUN 10), w^obj on the eps grid (k = 1) =================
NAMES = list(HEADS); BL = {nm: j for j, nm in enumerate(NAMES)}
with guard("holdout"):
    t2 = time.time(); Wcat = torch.cat([HEADS[nm].float() for nm in NAMES] + [WOG.float()], 1); sc = score_rp(ST, Hh, {0: Wcat}); col = lambda kk, j: sc[(0, kk)][:, j * C:(j + 1) * C].astype(np.float64)
    HS = {nm: col(K0, BL[nm]) for nm in NAMES}; no = len(NAMES); cand = {e: mAP(col(1, no + i), Yh) for i, e in enumerate(EPSG)}; eo = max(cand, key=cand.get); io = EPSG.index(eo); HS["w_obj"] = col(1, no + io)
    RES["selected_obj"] = {"eps": eo, "k": 1, "hold_mAP": cand[eo], "eps_at_grid_edge": eo in (EPSG[0], EPSG[-1]), "grid": {str(k): v for k, v in cand.items()}}
    RES["hold_mAP"] = {nm: mAP(v, Yh) for nm, v in HS.items()}; RES["checks"]["w_hold_mAP_minus_run10"] = RES["hold_mAP"]["w"] - s10["hold_mAP"]
    SEL = {}
    for v in VERS:
        cands = {(rho, r): RES["hold_mAP"][f"{v} r{r} rho{rho}"] for rho in RHO for r in ROUNDS}; (rho, r) = max(cands, key=cands.get)
        SEL[v] = {"rho": rho, "rounds": r, "name": f"{v} r{r} rho{rho}", "hold_mAP": cands[(rho, r)], "rho_at_grid_edge": rho in (RHO[0], RHO[-1]), "rounds_at_grid_edge": r == ROUNDS[-1]}
    RES["selected"] = SEL; RES["checks"]["L_incremental_vs_oneshot_hold_mAP"] = {f"r{r} rho{rho}": RES["hold_mAP"][f"Linc r{r} rho{rho}"] - RES["hold_mAP"][f"L r{r} rho{rho}"] for r in ROUNDS for rho in RHO}
    RES["checks"]["L_incremental_vs_oneshot_weight_max_rel"] = {f"r{r} rho{rho}": float((HEADS[f"Linc r{r} rho{rho}"] - HEADS[f"L r{r} rho{rho}"]).abs().max() / HEADS[f"L r{r} rho{rho}"].abs().max()) for r in ROUNDS for rho in RHO}
    X = np.concatenate([ST.cls, ST.mp], 1).astype(np.float32); Yf = Y.astype(np.float32); fg, sg2 = ridge_sel(X[F], Yf[F], X[Hh], Yh, X[F], Yf[F], grid=[sG["r_lam"]]); HS["G"] = fg(X[Hh])
    RES["checks"]["G_hold_mAP_minus_run10"] = mAP(HS["G"], Yh) - sG["hold_mAP"]; RES["timings"]["holdout_s"] = round(time.time() - t2, 1)
    print("selected", SEL, "w_obj eps", eo, "checks", RES["checks"], flush=True); save10()
    WT = torch.cat([HEADS[nm].float() for nm in NAMES] + [WOG[:, io * C:(io + 1) * C].float()], 1).cpu().numpy(); del sc, Wcat, HEADS; gc.collect(); torch.cuda.empty_cache() if cuda else None
assert not FAILED, f"failed: {FAILED}: stop"
# ================= test-C: one backbone pass =================
with guard("testc"):
    t3 = time.time(); np.savez(f"{WORK}/_r18_heads.npz", **{f"W_rp{D3}s0": WT}); files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], heads=f"{WORK}/_r18_heads.npz", pre=[f"rp{D3}s0"], ap=None) for g, c in enumerate(cut)}, "testc")
    cat = lambda nm: np.concatenate([np.load(f"{j['out']}_{nm}.npy") for j in js]); RES["pass_testc"] = {"seconds": round(time.time() - t3, 1), "workers": stt}
    OK0, OK1 = cat(f"rp{D3}s0_k{K0}"), cat(f"rp{D3}s0_k1"); TS = {nm: OK0[:, BL[nm] * C:(BL[nm] + 1) * C].astype(np.float64) for nm in NAMES}; TS["w_obj"] = OK1[:, no * C:(no + 1) * C].astype(np.float64)
    XT = np.concatenate([cat("cls"), cat("mp")], 1).astype(np.float32); TS["G"] = fg(XT); ref = VF["testc"][:, :DM].astype(np.float32); a_ = XT[:, :DM]
    RES["checks"]["testc_cls_vs_stored_cos_min"] = float(((a_ * ref).sum(1) / (np.linalg.norm(a_, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min())
    RES["checks"]["w_testc_maxabs_minus_run10"] = float(np.abs(TS["w"] - Z10["L[V3-8192]"]).max()); RES["checks"]["G_testc_maxabs_minus_run10"] = float(np.abs(TS["G"] - Z10["G"]).max())
    RES["testc"] = {nm: tab(v, EV["testc"]) for nm, v in TS.items()}
    for nm in ("w", "w_obj", "G", SEL["G"]["name"], SEL["L"]["name"]): print(f"{nm:18s} " + " ".join(f"{g}:{RES['testc'][nm][g]:6.2f}" for g in GR), flush=True)
    sv = lambda D_, keys: {k: D_[k].astype(np.float32) for k in keys}; main = ["w", "w_obj", "G"] + [nm for nm in NAMES if nm[0] in "GL" and not nm.startswith("Linc")]; inc = [nm for nm in NAMES if nm.startswith("Linc")]
    np.savez_compressed(f"{WORK}/run18_9k_{BACKBONE}_hold.npz", hold_ids=TR[ST.rows[Hh]], **sv(HS, main + inc))
    np.savez_compressed(f"{WORK}/run18_9k_{BACKBONE}_testc.npz", testc_ids=TC, **sv(TS, main)); np.savez_compressed(f"{WORK}/run18_9k_{BACKBONE}_testc_inc.npz", testc_ids=TC, **sv(TS, inc))
    np.savez_compressed(f"{WORK}/run18_9k_{BACKBONE}_cos.npz", ok=OK, kept_names=np.array(list(KEPT)), kept=np.stack(list(KEPT.values())), **{f"cos|{k}": v for k, v in COS.items()})
    RES["timings"]["testc_s"] = round(time.time() - t3, 1)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); RES["gpu_max_alloc_GB"] = max(torch.cuda.max_memory_allocated(d_) for d_ in DEVS) / 1e9 if cuda else 0
RES["seconds_run18"] = round(time.time() - T18, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"], RES["seconds_run18"], "s")
