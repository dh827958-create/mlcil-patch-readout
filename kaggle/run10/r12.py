# RUN 12: trained probes under naive sequential learning vs cumulative closed-form readouts. 18k level of RUN 10, both backbones, no-refit protocol (every
# model learns from the fit images of the level; nothing is selected here: lr / epochs / lambda / eps / k are the joint selections of RUN 10 l18).
# Protocols B0-C10 (8 tasks) and B40-C10 (5 tasks) as NB6: images of task t = fit images of the level with >= 1 class of task t; labels of task t only.
# No replay, no distillation, no pseudo-labels: a crude sequential baseline, not a continual-learning method.
#  LP-G (linear on standardised [CLS, mean patch]) and AP (7.15 M, RUN 10) continue from the previous task's weights; each task trains for the joint epoch
#  count with a fresh optimiser and the joint schedule. Seq-A: loss on the current task's outputs; Seq-B: loss on every seen class, absent labels negative.
#  L[V3 RP 8192] and G: cumulative closed form, dedup (Gram / mean from first appearances) and naive (every task image counted again).
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("r10_worker.py", "r12_worker.py").replace("results_run10_{KIND}_", "results_run12_"))
RES["run"] = 12; cuda = dv.type == "cuda"; RES["note"] = "naive sequential baseline (no replay, no distillation, no pseudo-labels); not a continual-learning method"
loc = {t: os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_{t}.npy", recursive=True))[0]) for t in ("a", "b")}; ST = Store([(loc["a"], "a"), (loc["b"], "b")])
J10 = json.load(open(sorted(glob.glob(f"{INPUT}/**/results_run10_l18_{BACKBONE}.json", recursive=True))[0]))["levels"]["18k"]
R10 = np.load(sorted(glob.glob(f"{INPUT}/**/run10_18k_{BACKBONE}_testc_scores.npz", recursive=True))[0]); assert (R10["ids"] == TC).all()
SELJ = {"LP-G": J10["selected"]["LP-G"], "AP": J10["AP"]["selected"], "L": J10["selected"]["L[V3-8192]"], "G": J10["selected"]["G"]}; RES["joint_selection_used"] = SELJ
YL = Ytr[ST.rows]; FPOS = np.where(~HOLD[ST.rows])[0]                                  # positions (in the store) of the fit images of the level
FIRST = {p: L[f"full_first_{p}"][ST.rows] for p in PROT}
TASKS = {p: [{"cls": cls, "rep": FPOS[YL[FPOS][:, cls].any(1)], "ded": FPOS[FIRST[p][FPOS] == t]} for t, cls in enumerate(tasks)] for p, tasks in PROT.items()}
RES["tasks"] = {p: [{"n_rep": int(len(x["rep"])), "n_ded": int(len(x["ded"])), "classes": [int(c) for c in x["cls"]]} for x in T] for p, T in TASKS.items()}
for p, T in TASKS.items(): assert sum(len(x["ded"]) for x in T) == len(FPOS) and len(np.unique(np.concatenate([x["ded"] for x in T]))) == len(FPOS), p
print({p: [(x["n_rep"], x["n_ded"]) for x in v] for p, v in RES["tasks"].items()}, flush=True); save10()
XF = np.concatenate([ST.cls, ST.mp], 1).astype(np.float32); XT = VF["testc"].astype(np.float32); SC = {}   # SC[(method, protocol, variant)] = list of test-C scores after each task
def ymask(rows, cols): y = np.zeros((len(rows), C), np.float32); y[:, cols] = YL[rows][:, cols]; return y
# ================= G: cumulative closed form on [CLS, mean patch] (dedup / naive), lambda of the joint selection =================
with guard("G"):
    r = SELJ["G"]["r_lam"]
    for p, T in TASKS.items():
        acc = {v: {"n": 0.0, "s": 0, "S": 0} for v in ("dedup", "naive")}; xy = {"sy": 0, "SY": 0}; SC[("G", p, "dedup")] = []; SC[("G", p, "naive")] = []
        for t in T:
            for v, rows in (("dedup", t["ded"]), ("naive", t["rep"])):
                X = XF[rows].astype(np.float64); acc[v]["n"] += len(rows); acc[v]["s"] = acc[v]["s"] + X.sum(0); acc[v]["S"] = acc[v]["S"] + X.T @ X
            X = XF[t["rep"]].astype(np.float64); y = ymask(t["rep"], t["cls"]).astype(np.float64); xy["sy"] = xy["sy"] + y.sum(0); xy["SY"] = xy["SY"] + X.T @ y
            for v in ("dedup", "naive"):
                a = acc[v]; n = a["n"]; mu = a["s"] / n; Gc = a["S"] - n * np.outer(mu, mu); yb = xy["sy"] / n; XtY = xy["SY"] - n * np.outer(mu, yb); d = Gc.shape[0]
                Wg = np.linalg.solve(Gc + r * np.trace(Gc) / d * np.eye(d), XtY); SC[("G", p, v)].append((XT - mu) @ Wg + yb)
# ================= LP-G sequential (Seq-A / Seq-B) =================
with guard("LP-G"):
    lr, ep = SELJ["LP-G"]["lr"], SELJ["LP-G"]["epoch"]; EPA_ = EPA
    for p, T in TASKS.items():
        X0 = XF[T[0]["rep"]]; mu, sd = X0.mean(0), X0.std(0) + 1e-6; XS = torch.tensor((XF - mu) / sd, device=dv); XTs = torch.tensor((XT - mu) / sd, device=dv)   # standardisation of task 1
        for var in ("A", "B"):
            torch.manual_seed(0); lin = torch.nn.Linear(XF.shape[1], C).to(dv); gen = torch.Generator().manual_seed(0); seen = []; SC[("LP-G", p, var)] = []
            for t in T:
                seen = seen + list(t["cls"]); cols = torch.tensor(t["cls"] if var == "A" else seen, device=dv); rows = t["rep"]; rt = torch.tensor(rows, device=dv); Yt = torch.tensor(ymask(rows, t["cls"]), device=dv); n = len(rows)
                opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=0.0); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPA_ * ((n + BS_ - 1) // BS_))
                for e in range(ep):
                    perm = torch.randperm(n, generator=gen).to(dv)
                    for a in range(0, n, BS_):
                        i = perm[a:a + BS_]; opt.zero_grad(); out = lin(XS[rt[i]]); torch.nn.functional.binary_cross_entropy_with_logits(out[:, cols], Yt[i][:, cols]).backward(); opt.step(); sch.step()
                with torch.no_grad(): SC[("LP-G", p, var)].append(lin(XTs).cpu().numpy().astype(np.float64))
            print(f"[LP-G {p} Seq-{var}] done", flush=True)
# ================= L[V3 RP 8192]: cumulative closed form (dedup / naive), one GPU per protocol =================
with guard("L"):
    eps, K_ = SELJ["L"]["eps"], int(SELJ["L"]["k"]); LW = {}; WDEV = {}
    def solve1(a, cps, cn, d):
        nP = a["nP"]; mu = a["s"] / nP; S = a["S"] / nP - torch.outer(mu, mu); dif = cps / (NPI * cn.clamp(min=1))[:, None] - mu[None]
        return torch.linalg.solve(S + eps * torch.trace(S) / S.shape[0] * torch.eye(S.shape[0], dtype=S.dtype, device=d), dif.T)
    def run_L(p, d):
        R = rp(D3, d); z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=d); A = {v: {"nP": 0.0, "s": z(D3), "S": z(D3, D3)} for v in ("dedup", "naive")}
        cps, cn = z(C, D3), z(C); out = {("dedup"): [], ("naive"): []}; seen = []
        for t in TASKS[p]:
            rows = t["rep"]; ded = set(t["ded"].tolist()); seen = seen + list(t["cls"])
            for b0 in range(0, len(rows), 32):
                js = rows[b0:b0 + 32]; p_ = torch.from_numpy(ST.patches(js)).to(d).float(); b = len(js); X = p_.reshape(-1, DM); h = torch.relu(X @ R); hs = h.view(b, NPI, D3).sum(1).double()
                y = torch.tensor(ymask(js, t["cls"]), dtype=torch.float64, device=d); cps += y.T @ hs; cn += y.sum(0)
                A["naive"]["nP"] += X.shape[0]; A["naive"]["s"] += hs.sum(0); A["naive"]["S"] += (h.T @ h).double()
                m = torch.tensor([j in ded for j in js], device=d)
                if m.any(): hm = h.view(b, NPI, D3)[m].reshape(-1, D3); A["dedup"]["nP"] += hm.shape[0]; A["dedup"]["s"] += hs[m].sum(0); A["dedup"]["S"] += (hm.T @ hm).double(); del hm
                del h, X, p_
            for v in ("dedup", "naive"):
                W = solve1(A[v], cps, cn, d); W[:, [c for c in range(C) if c not in seen]] = 0; out[v].append(W.float().cpu().numpy())
            print(f"[L {p}] task {len(out['dedup'])} done", flush=True)
        LW[p] = out; WDEV[p] = A["dedup"]["nP"]
    def run_joint(d_list):   # joint statistics exactly as RUN 10 (fit images, two halves), for the weight comparison
        parts = np.array_split(FPOS, len(d_list)); res = [None] * len(d_list)
        def w(i):
            d = d_list[i]; R = rp(D3, d); z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=d); a = {"nP": 0.0, "s": z(D3), "S": z(D3, D3), "c": z(C, D3), "cn": z(C)}
            for b0 in range(0, len(parts[i]), 32):
                js = parts[i][b0:b0 + 32]; p_ = torch.from_numpy(ST.patches(js)).to(d).float(); b = len(js); X = p_.reshape(-1, DM); h = torch.relu(X @ R); hs = h.view(b, NPI, D3).sum(1).double()
                y = torch.tensor(YL[js], dtype=torch.float64, device=d); a["nP"] += X.shape[0]; a["s"] += hs.sum(0); a["S"] += (h.T @ h).double(); a["c"] += y.T @ hs; a["cn"] += y.sum(0); del h, X, p_
            res[i] = a
        th = [threading.Thread(target=w, args=(i,)) for i in range(len(d_list))]; [x.start() for x in th]; [x.join() for x in th]
        a = {k: sum((r_[k].to(dv) if torch.is_tensor(r_[k]) else r_[k]) for r_ in res) for k in res[0]}; return solve1(a, a["c"], a["cn"], dv).float().cpu().numpy()
    G2 = DEVS if cuda else [dv, dv]; th = [threading.Thread(target=run_L, args=(p, G2[i % len(G2)])) for i, p in enumerate(PROT)]; [x.start() for x in th]; [x.join() for x in th]
    WJ = run_joint(G2 if cuda else [dv]); RES["L_weights_vs_joint"] = {}
    for p in PROT:
        Wd = LW[p]["dedup"][-1]; RES["L_weights_vs_joint"][p] = {"max_rel": float(np.abs(Wd - WJ).max() / np.abs(WJ).max()), "max_abs": float(np.abs(Wd - WJ).max())}
    print("L weights vs joint", RES["L_weights_vs_joint"], flush=True); torch.cuda.empty_cache() if cuda else None; save10()
# ================= AP sequential (Seq-A / Seq-B trained together on the same batches), one GPU per protocol =================
with guard("AP"):
    lr, ep = SELJ["AP"]["lr"], SELJ["AP"]["epoch"]; EPS30, WU, BSZ = (30, 2, 128) if not DRYRUN else (4, 1, 4); APP = {}
    def run_AP(p, d):
        Ms = {}
        for var in ("A", "B"): torch.manual_seed(0); Ms[var] = AP(DM).to(d)
        seen = []; gen = np.random.RandomState(0); paths = {"A": [], "B": []}; lossf = torch.nn.functional.binary_cross_entropy_with_logits
        for ti, t in enumerate(TASKS[p]):
            seen = seen + list(t["cls"]); rows = t["rep"]; nb = math.ceil(len(rows) / BSZ); T_, Wu = EPS30 * nb, WU * nb; cols = {"A": torch.tensor(t["cls"], device=d), "B": torch.tensor(seen, device=d)}
            OPT = {}
            for var, m in Ms.items():
                o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01); OPT[var] = (o, torch.optim.lr_scheduler.LambdaLR(o, lambda s, T_=T_, Wu=Wu: (s + 1) / Wu if s < Wu else 0.5 * (1 + math.cos(math.pi * (s - Wu) / max(1, T_ - Wu)))), torch.amp.GradScaler("cuda", enabled=cuda))
            q = queue.Queue(maxsize=4)
            def prod():
                for e in range(ep):
                    perm = gen.permutation(rows)
                    for a in range(0, len(perm), BSZ): js = perm[a:a + BSZ]; q.put((torch.from_numpy(ST.patches(js)), torch.from_numpy(ST.cls[js]), torch.from_numpy(ymask(js, t["cls"]))))
                q.put(None)
            threading.Thread(target=prod, daemon=True).start()
            while (it := q.get()) is not None:
                P_, C_, Y_ = (x.to(d, non_blocking=True) for x in it)
                for var, m in Ms.items():
                    o, sch, sc = OPT[var]; m.train(); o.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=cuda): out = m(C_.float(), P_.float())
                    sc.scale(lossf(out.float()[:, cols[var]], Y_[:, cols[var]])).backward(); sc.step(o); sc.update(); sch.step()
            for var, m in Ms.items(): f = f"{WORK}/_ap12_{p}_{var}_{ti}.pt"; torch.save(m.state_dict(), f); paths[var].append(f)
            print(f"[AP {p}] task {ti + 1} done", flush=True)
        APP[p] = paths
    t0 = time.time(); th = [threading.Thread(target=run_AP, args=(p, G2[i % len(G2)])) for i, p in enumerate(PROT)]; [x.start() for x in th]; [x.join() for x in th]; RES["AP_seconds"] = round(time.time() - t0, 1); save10()
assert not FAILED, f"failed: {FAILED}: stop"
# ================= test-C pass: every closed-form snapshot and every AP snapshot =================
with guard("testc"):
    t = time.time(); Wcols, idx = [], {}
    for p in PROT:
        for v in ("dedup", "naive"):
            for ti, W in enumerate(LW[p][v]): idx[("L", p, v, ti)] = len(Wcols); Wcols.append(W)
    idx[("Ljoint",)] = len(Wcols); Wcols.append(WJ); np.save(f"{WORK}/_r12_W.npy", np.concatenate(Wcols, 1)); models = {f"{p}|{var}|{ti}": f for p in PROT for var in ("A", "B") for ti, f in enumerate(APP[p][var])}
    files = [fname("train2014", i) for i in TC]; cut = np.array_split(np.arange(len(files)), NGPU)
    js, stt = run_workers({g: dict(mode="score", files=[files[i] for i in c], W=f"{WORK}/_r12_W.npy", k=K_, D=D3, models=models) for g, c in enumerate(cut)}, "testc12")
    OL = np.concatenate([np.load(f"{j['out']}_L.npy") for j in js]); OA = np.concatenate([np.load(f"{j['out']}_AP.npy") for j in js], 1); order = stt["g0"]["model_order"]
    a = np.concatenate([np.load(f"{j['out']}_cls.npy") for j in js]).astype(np.float32); ref = VF["testc"][:, :DM].astype(np.float32)
    RES["checks"]["testc_cls_vs_stored_cos_min"] = float(((a * ref).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)).min()); RES["testc_pass"] = {"seconds": round(time.time() - t, 1), "workers": stt}
    j = idx.pop(("Ljoint",)); LJ = OL[:, j * C:(j + 1) * C].astype(np.float64)
    for (m_, p, v, ti), j in idx.items(): SC.setdefault((m_, p, v), []).append(OL[:, j * C:(j + 1) * C].astype(np.float64))
    RES["checks"]["L_joint_recomputed_here_minus_run10_testc"] = {g: tab(LJ, EV["testc"])[g] - tab(R10["L[V3-8192]"], EV["testc"])[g] for g in GR}
    RES["checks"]["L_dedup_final_minus_joint_recomputed_here_all"] = {p: tab(SC[("L", p, "dedup")][-1], EV["testc"])["all"] - tab(LJ, EV["testc"])["all"] for p in PROT}; print("L checks", RES["checks"], flush=True)
    for k_, nm in enumerate(order): p, var, ti = nm.split("|"); SC.setdefault(("AP", p, var), []).append(OA[k_].astype(np.float64))
# ================= report =================
JOINT = {"LP-G": R10["LP-G"].astype(np.float64), "AP": R10["AP"].astype(np.float64), "L": R10["L[V3-8192]"].astype(np.float64), "G": R10["G"].astype(np.float64)}
name = lambda m_, p, v: f"{m_} {p} {'Seq-' + v if m_ in ('LP-G', 'AP') else v}"
with guard("report"):
    FIN = {name(*k): v[-1] for k, v in SC.items()}; FIN.update({f"{m_} (gộp)": s for m_, s in JOINT.items()}); RES["testc_final"] = {m: tab(s, EV["testc"]) for m, s in FIN.items()}
    RES["final_minus_joint"] = {name(*k): {g: RES["testc_final"][name(*k)][g] - RES["testc_final"][f"{k[0]} (gộp)"][g] for g in GR} for k in SC}
    RES["per_class_split"] = {}; RES["curves"] = {}
    for p, T in TASKS.items():
        f_, l_ = list(T[0]["cls"]), list(T[-1]["cls"])
        for k, v in SC.items():
            if k[1] != p: continue
            RES["per_class_split"][name(*k)] = {"first_task_classes": evaluate(v[-1], EV["testc"], f_)["all"][0], "last_task_classes": evaluate(v[-1], EV["testc"], l_)["all"][0]}
            seen = []; RES["curves"][name(*k)] = []
            for ti, t in enumerate(T): seen = seen + list(t["cls"]); RES["curves"][name(*k)].append(evaluate(v[ti], EV["testc"], seen)["all"][0])
        for m_, s in JOINT.items(): RES["per_class_split"][f"{m_} (gộp) [{p}]"] = {"first_task_classes": evaluate(s, EV["testc"], f_)["all"][0], "last_task_classes": evaluate(s, EV["testc"], l_)["all"][0]}
    save10(); RES["ci"] = boot(FIN, EV["testc"], [(name(*k), f"{k[0]} (gộp)") for k in SC])
    for m, v in RES["testc_final"].items(): print(f"{m:26s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
    D_ = lambda k: RES["final_minus_joint"][k]["all"]; TF = RES["testc_final"]
    s1 = {p: D_(name("L", p, "dedup")) for p in PROT}; RES["predictions"]["S1"] = {"diff": s1, "pass": all(abs(x) <= 0.05 for x in s1.values())}
    RES["predictions"]["S2"] = {"diff": D_(name("AP", "B0-C10", "B")), "pass": D_(name("AP", "B0-C10", "B")) <= -5.0}
    RES["predictions"]["S3"] = {"diff": D_(name("LP-G", "B0-C10", "B")), "pass": D_(name("LP-G", "B0-C10", "B")) <= -3.0}
    best = max(TF[name("AP", "B0-C10", "A")]["all"], TF[name("AP", "B0-C10", "B")]["all"]); s4 = TF[name("L", "B0-C10", "dedup")]["all"] - best
    RES["predictions"]["S4"] = {"diff": s4, "best_sequential_AP": best, "pass": s4 >= 2.0}
    for k in ("S1", "S2", "S3", "S4"): print(k, RES["predictions"][k], "->", "ĐÚNG" if RES["predictions"][k]["pass"] else "SAI", flush=True)
    np.savez_compressed(f"{WORK}/run12_18k_{BACKBONE}_testc_final_scores.npz", ids=TC, **{m: s.astype(np.float32) for m, s in FIN.items() if "gộp" not in m})
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["seconds_run12"] = round(time.time() - T10, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"], RES["seconds_run12"], "s")
