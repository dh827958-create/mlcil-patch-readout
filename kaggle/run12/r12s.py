# RUN 12 add-on: S = z(G) + alpha z(L[RP 8192]) with the incremental closed-form heads of RUN 12 (18k level, B40-C10 / B0-C10, dedup / naive).
# Re-runs the G and L parts of RUN 12 unchanged (same task lists, lambda / eps / k of the RUN 10 joint selection) from the stored RUN 10 features and
# patch tokens (no backbone pass for learning); LP-G and AP are not re-run. The weights after the last task score the 18k holdout (stored patches)
# and test-C (one backbone pass, only to check the stored RUN 12 test-C scores and to keep test-C scores from the same weights).
# Check (mandatory): every recomputed test-C score of G and L within 1e-3 of the stored RUN 12 score and mAP all within 0.01; otherwise stop, no S.
# S: z statistics of G and L on the holdout (mean, std + 1e-8 per class, as RUN 8 / RUN 10 S); alpha (a) selected on the holdout over A_GRID,
# (b) fixed to 5 (alpha of the joint RUN 10 S at 18k, both backbones). test-C S from the stored RUN 12 scores (reported) and from this pass.
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("r10_worker.py", "r12s_worker.py").replace("results_run10_{KIND}_", "results_run12s_"))
RES["run"] = "12 add-on S"; cuda = dv.type == "cuda"; ALPHA_JOINT = 5.0; TOL_SCORE, TOL_MAP = 1e-3, 0.01
loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in ("a", "b")}; ST = Store([(loc["a"], "a"), (loc["b"], "b")])
J10 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run10_l18_{BACKBONE}.json", recursive=True))[0]))["levels"]["18k"]
R12 = np.load(sorted(glob.glob(f"{INPUT}/**/run12_18k_{BACKBONE}_testc_final_scores.npz", recursive=True))[0]); assert (R12["ids"] == TC).all()
J12 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run12_{BACKBONE}.json", recursive=True))[0]))
SELJ = {"L": J10["selected"]["L[V3-8192]"], "G": J10["selected"]["G"]}; RES["joint_selection_used"] = SELJ; assert SELJ == {k: J12["joint_selection_used"][k] for k in ("L", "G")}
YL = Ytr[ST.rows]; FPOS = np.where(~HOLD[ST.rows])[0]; HPOS = np.where(HOLD[ST.rows])[0]; Yh = YL[HPOS].astype(np.uint8)   # positions in the store
FIRST = {p: L[f"full_first_{p}"][ST.rows] for p in PROT}
TASKS = {p: [{"cls": cls, "rep": FPOS[YL[FPOS][:, cls].any(1)], "ded": FPOS[FIRST[p][FPOS] == t]} for t, cls in enumerate(tasks)] for p, tasks in PROT.items()}
RES["tasks"] = {p: [{"n_rep": int(len(x["rep"])), "n_ded": int(len(x["ded"])), "classes": [int(c) for c in x["cls"]]} for x in T] for p, T in TASKS.items()}
assert RES["tasks"] == J12["tasks"], "task lists differ from RUN 12"
for p, T in TASKS.items(): assert sum(len(x["ded"]) for x in T) == len(FPOS) and len(np.unique(np.concatenate([x["ded"] for x in T]))) == len(FPOS), p
RES["n"] = {"fit": int(len(FPOS)), "hold": int(len(HPOS)), "testc": int(len(TC))}; print(RES["n"], flush=True); save10()
XF = np.concatenate([ST.cls, ST.mp], 1).astype(np.float32); XT = VF["testc"].astype(np.float32)
def ymask(rows, cols): y = np.zeros((len(rows), C), np.float32); y[:, cols] = YL[rows][:, cols]; return y
VAR = ("dedup", "naive"); KEYS = [(m_, p, v) for m_ in ("G", "L") for p in PROT for v in VAR]; nm = lambda m_, p, v: f"{m_} {p} {v}"
HS, TS, SAVE = {}, {}, {}     # holdout scores, test-C scores of this notebook, arrays to save
# ================= G: cumulative closed form on [CLS, mean patch] (dedup / naive), lambda of the joint selection (RUN 12 code; weights after the last task) =================
with guard("G"):
    t0 = time.time(); r = SELJ["G"]["r_lam"]
    for p, T in TASKS.items():
        acc = {v: {"n": 0.0, "s": 0, "S": 0} for v in ("dedup", "naive")}; xy = {"sy": 0, "SY": 0}
        for t in T:
            for v, rows in (("dedup", t["ded"]), ("naive", t["rep"])):
                X = XF[rows].astype(np.float64); acc[v]["n"] += len(rows); acc[v]["s"] = acc[v]["s"] + X.sum(0); acc[v]["S"] = acc[v]["S"] + X.T @ X
            X = XF[t["rep"]].astype(np.float64); y = ymask(t["rep"], t["cls"]).astype(np.float64); xy["sy"] = xy["sy"] + y.sum(0); xy["SY"] = xy["SY"] + X.T @ y
        for v in ("dedup", "naive"):
            a = acc[v]; n = a["n"]; mu = a["s"] / n; Gc = a["S"] - n * np.outer(mu, mu); yb = xy["sy"] / n; XtY = xy["SY"] - n * np.outer(mu, yb); d = Gc.shape[0]
            Wg = np.linalg.solve(Gc + r * np.trace(Gc) / d * np.eye(d), XtY)
            HS[("G", p, v)] = (XF[HPOS] - mu) @ Wg + yb; TS[("G", p, v)] = (XT - mu) @ Wg + yb; SAVE.update({f"W_{nm('G', p, v)}": Wg, f"mu_{nm('G', p, v)}": mu, f"yb_{nm('G', p, v)}": yb})
    RES["seconds_G"] = round(time.time() - t0, 1); print("G done", RES["seconds_G"], flush=True)
# ================= L[V3 RP 8192]: cumulative closed form (dedup / naive), one GPU per protocol (RUN 12 code) =================
with guard("L"):
    t0 = time.time(); eps, K_ = SELJ["L"]["eps"], int(SELJ["L"]["k"]); LW = {}
    SOLVE_LOCK = threading.Lock()   # torch.linalg lazy init is not thread-safe: warm it up on each device in the main thread, then solve one at a time
    def solve1(a, cps, cn, d):
        nP = a["nP"]; mu = a["s"] / nP; S = a["S"] / nP - torch.outer(mu, mu); dif = cps / (NPI * cn.clamp(min=1))[:, None] - mu[None]
        return torch.linalg.solve(S + eps * torch.trace(S) / S.shape[0] * torch.eye(S.shape[0], dtype=S.dtype, device=d), dif.T)
    def run_L(p, d):
        R = rp(D3, d); z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=d); A = {v: {"nP": 0.0, "s": z(D3), "S": z(D3, D3)} for v in ("dedup", "naive")}
        cps, cn = z(C, D3), z(C); out = {("dedup"): [], ("naive"): []}; seen = []
        for ti, t in enumerate(TASKS[p]):
            rows = t["rep"]; ded = set(t["ded"].tolist()); seen = seen + list(t["cls"])
            for b0 in range(0, len(rows), 32):
                js = rows[b0:b0 + 32]; p_ = torch.from_numpy(ST.patches(js)).to(d).float(); b = len(js); X = p_.reshape(-1, DM); h = torch.relu(X @ R); hs = h.view(b, NPI, D3).sum(1).double()
                y = torch.tensor(ymask(js, t["cls"]), dtype=torch.float64, device=d); cps += y.T @ hs; cn += y.sum(0)
                A["naive"]["nP"] += X.shape[0]; A["naive"]["s"] += hs.sum(0); A["naive"]["S"] += (h.T @ h).double()
                m = torch.tensor([j in ded for j in js], device=d)
                if m.any(): hm = h.view(b, NPI, D3)[m].reshape(-1, D3); A["dedup"]["nP"] += hm.shape[0]; A["dedup"]["s"] += hs[m].sum(0); A["dedup"]["S"] += (hm.T @ hm).double(); del hm
                del h, X, p_
            print(f"[L {p}] task {ti + 1} stats done", flush=True)
        for v in ("dedup", "naive"):
            with SOLVE_LOCK: W = solve1(A[v], cps, cn, d)
            W[:, [c for c in range(C) if c not in seen]] = 0; out[v].append(W.float().cpu().numpy())
        LW[p] = out
    G2 = DEVS if cuda else [dv, dv]
    for d_ in set(G2): torch.linalg.solve(torch.eye(2, dtype=torch.float64, device=d_), torch.ones(2, 1, dtype=torch.float64, device=d_))
    th = [threading.Thread(target=run_L, args=(p, G2[i % len(G2)])) for i, p in enumerate(PROT)]; [x.start() for x in th]; [x.join() for x in th]
    assert all(p in LW for p in PROT), "L failed"
    LK = [(p, v) for p in PROT for v in VAR]; Wall = np.concatenate([LW[p][v][-1] for p, v in LK], 1)
    for p, v in LK: SAVE[f"W_{nm('L', p, v)}"] = LW[p][v][-1]
    RES["seconds_L"] = round(time.time() - t0, 1); torch.cuda.empty_cache() if cuda else None
    t0 = time.time(); sc = score_heads(ST, HPOS, {f"rp{D3}": (torch.tensor(Wall, device=dv), None, None)})[(f"rp{D3}", K_)]
    for j, (p, v) in enumerate(LK): HS[("L", p, v)] = sc[:, j * C:(j + 1) * C].astype(np.float64)
    RES["seconds_L_holdout"] = round(time.time() - t0, 1); print("L done", RES["seconds_L"], RES["seconds_L_holdout"], flush=True); save10()
assert not FAILED, f"failed: {FAILED}: stop"
# ================= test-C backbone pass (L after the last task) =================
with guard("testc"):
    t = time.time(); np.save(f"{WORK}/_r12s_W.npy", Wall); files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], W=f"{WORK}/_r12s_W.npy", k=K_, D=D3) for g, c in enumerate(cut)}, "testc12s")
    OL = np.concatenate([np.load(f"{j['out']}_L.npy") for j in js]); a = np.concatenate([np.load(f"{j['out']}_cls.npy") for j in js]).astype(np.float32); ref = VF["testc"][:, :DM].astype(np.float32)
    RES["checks"]["testc_cls_vs_stored_cos_min"] = float(((a * ref).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min()); RES["testc_pass"] = {"seconds": round(time.time() - t, 1), "workers": stt}
    for j, (p, v) in enumerate(LK): TS[("L", p, v)] = OL[:, j * C:(j + 1) * C].astype(np.float64)
assert not FAILED, f"failed: {FAILED}: stop"
# ================= mandatory check against the stored RUN 12 test-C scores =================
CK = {}
for k in KEYS:
    st_ = R12[nm(*k)].astype(np.float64); CK[nm(*k)] = {"maxabs_score": float(np.abs(TS[k] - st_).max()), "mAP_all_here": tab(TS[k], EV["testc"])["all"], "mAP_all_run12": tab(st_, EV["testc"])["all"]}
    CK[nm(*k)]["mAP_all_diff"] = CK[nm(*k)]["mAP_all_here"] - CK[nm(*k)]["mAP_all_run12"]; CK[nm(*k)]["pass"] = bool(CK[nm(*k)]["maxabs_score"] <= TOL_SCORE and abs(CK[nm(*k)]["mAP_all_diff"]) <= TOL_MAP)
RES["checks"]["testc_vs_run12"] = CK; RES["checks"]["testc_vs_run12_pass"] = all(x["pass"] for x in CK.values())
RES["checks"]["hold_mAP"] = {nm(*k): mAP(HS[k], Yh) for k in KEYS}
RES["checks"]["hold_mAP_dedup_minus_run10_joint"] = {p: {"G": mAP(HS[("G", p, "dedup")], Yh) - SELJ["G"]["hold_mAP"], "L": mAP(HS[("L", p, "dedup")], Yh) - SELJ["L"]["hold_mAP"]} for p in PROT}
for k_, x in CK.items(): print(f"check {k_:22s} max|diff| {x['maxabs_score']:.2e}  mAP all {x['mAP_all_diff']:+.4f}  {'OK' if x['pass'] else 'FAIL'}", flush=True)
print("holdout dedup - RUN 10 joint", RES["checks"]["hold_mAP_dedup_minus_run10_joint"], flush=True); save10()
for k in KEYS: SAVE[f"hold_{nm(*k)}"] = HS[k].astype(np.float32); SAVE[f"testc_{nm(*k)}"] = TS[k].astype(np.float32)
np.savez_compressed(f"{WORK}/run12s_18k_{BACKBONE}.npz", hold_ids=TR[ST.rows[HPOS]], testc_ids=TC, **SAVE)
if not RES["checks"]["testc_vs_run12_pass"] and not DRYRUN:
    RES["status"] = "STOPPED: recomputed test-C scores differ from RUN 12 (no S)"; save10(); raise SystemExit(RES["status"])
# ================= S = z(G) + alpha z(L) =================
with guard("S"):
    RES["S"] = {}; SV = {}
    for p in PROT:
        for v in VAR:
            HG, HL = HS[("G", p, v)], HS[("L", p, v)]; zG, zL = zs(HG), zs(HL); cur = {x: mAP(zz(HG, zG) + x * zz(HL, zL), Yh) for x in A_GRID}; aS = max(cur, key=cur.get)
            SV.update({f"zmean_{nm('G', p, v)}": zG[0], f"zstd_{nm('G', p, v)}": zG[1], f"zmean_{nm('L', p, v)}": zL[0], f"zstd_{nm('L', p, v)}": zL[1]}); R_ = {"alpha_selected": aS,
                  "alpha_at_grid_edge": aS in (A_GRID[0], A_GRID[-1]), "alpha_changed_vs_joint": aS != ALPHA_JOINT, "hold_curve": cur, "testc": {}}
            for src, (TG, TL) in {"run12": (R12[nm("G", p, v)].astype(np.float64), R12[nm("L", p, v)].astype(np.float64)), "here": (TS[("G", p, v)], TS[("L", p, v)])}.items():
                for ver, al in (("a", aS), ("b", ALPHA_JOINT)):
                    s_ = zz(TG, zG) + al * zz(TL, zL); SV[f"S{ver}_{src} {p} {v}"] = s_.astype(np.float32); R_["testc"][f"S{ver} {src}"] = tab(s_, EV["testc"])
            R_["Sa_here_minus_run12_all"] = R_["testc"]["Sa here"]["all"] - R_["testc"]["Sa run12"]["all"]; R_["Sb_here_minus_run12_all"] = R_["testc"]["Sb here"]["all"] - R_["testc"]["Sb run12"]["all"]
            RES["S"][f"{p} {v}"] = R_; print(f"S {p} {v}: alpha {aS} | Sa {R_['testc']['Sa run12']['all']:.3f} | Sb {R_['testc']['Sb run12']['all']:.3f} | here-run12 {R_['Sa_here_minus_run12_all']:+.4f} {R_['Sb_here_minus_run12_all']:+.4f}", flush=True)
    np.savez_compressed(f"{WORK}/run12s_18k_{BACKBONE}_S.npz", testc_ids=TC, **SV); save10()
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["seconds_run12s"] = round(time.time() - T10, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"], RES["seconds_run12s"], "s")
