# RUN 6 P3 (Objects365, features of Run 3, 20k learning images): LP-G as in P1, with U4[LP] and S[LP] as in Run 5; G, S, U4 of Run 3 recomputed
# from the stored Run 3 parts with the Run 3 code (checked against the Run 3 table). No re-extraction.
import os, sys, glob, re as _re
_src = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r3_main.py").read()
_PD = os.path.dirname(os.path.dirname(sorted(glob.glob(f"{os.environ.get('NB2_INPUT', '/kaggle/input')}/**/p0/blocks.npz", recursive=True))[0]))
_seg = lambda a, b: _src[_src.index(a): _src.index(b)]
exec(_src[:_src.index('with guard("files"):')])                                                     # setup, lists, labels / box ratios (metadata from the dataset json)
NPI = (IMG_SIZE // PATCH) ** 2; PD = np.load(f"{_PD}/p0/patch_val.npy", mmap_mode="r").shape[2]
exec(_seg("# ---------- assemble", "# ---------- NB4").replace('f"{WORK}/p{g}', 'f"{_PD}/p{g}'))      # features, block statistics, holdout and evaluation patches
_fit = _seg("R_LAM = [1e-7", "# ---------- evaluation")
exec(_fit.replace('RP_DIMS = [2048, 10000] if not DRYRUN else [64, 256]', 'RP_DIMS = []').replace("np.savez_compressed(", "(lambda *a, **k: None)("))   # Run 3 fit; RanPAC variants of (1) not needed
exec(_seg("# ---------- evaluation", 'with guard("bootstrap"):').replace('T.to_csv(f"{WORK}/run3_', 'T.to_csv(f"{WORK}/run6_o365_run3recomputed_'))
def save6(): json.dump(RES, open(f"{WORK}/results_run6_o365_{BACKBONE}.json", "w"), indent=1, default=float)
save_res = save6; RES["predictions"] = {}; RES["P3"] = {}; T06 = time.time()
R3 = sorted(glob.glob(f"{INPUT}/**/run3_{BACKBONE}_eval.csv", recursive=True))
if R3:   # recomputed Run 3 numbers must equal the stored Run 3 table
    r3 = pd.read_csv(R3[0]); RES["checks"]["run3_reproduced_max_abs"] = float(max(abs(q(m, g) - float(r3[(r3.method == m) & (r3.group == g)]["mAP"].iloc[0])) for m in ["(2) G", "(4) L", "S", "U4"] for g in GR))
    print("Run 3 table reproduced (max |diff| mAP):", RES["checks"]["run3_reproduced_max_abs"])
EPA = 300 if not DRYRUN else 20; EVERY = 10 if not DRYRUN else 5; LRS = [3e-4, 1e-3]; BS_ = 256
def train(Xa, Ya, lr, epochs, Xev=None, Yev=None, stop=None):
    torch.manual_seed(0); mu, sd = Xa.mean(0), Xa.std(0) + 1e-6; stop = stop or epochs
    Xs = torch.tensor((Xa - mu) / sd, device=dv); Yt = torch.tensor(Ya, dtype=torch.float32, device=dv); n = len(Xs); lin = torch.nn.Linear(Xs.shape[1], Ya.shape[1]).to(dv)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=0.0); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n + BS_ - 1) // BS_))
    g = torch.Generator().manual_seed(0); lossf = torch.nn.BCEWithLogitsLoss(); curve = {}; Xe = torch.tensor((Xev - mu) / sd, device=dv) if Xev is not None else None
    for ep in range(1, stop + 1):
        perm = torch.randperm(n, generator=g).to(dv)
        for a in range(0, n, BS_):
            i = perm[a:a + BS_]; opt.zero_grad(); lossf(lin(Xs[i]), Yt[i]).backward(); opt.step(); sch.step()
        if Xe is not None and ep % EVERY == 0:
            with torch.no_grad(): curve[ep] = mAP(lin(Xe).cpu().numpy(), Yev)
    return (lambda X: lin(torch.tensor((X - mu) / sd, device=dv)).detach().cpu().numpy().astype(np.float64)), curve
with guard("P3_LP"):
    XL = FT.astype(np.float32); Yl = YL.astype(np.float32); Hh = np.where(HOLD)[0]; Ff = np.where(~HOLD)[0]; grid = {}; curves = {}
    for lr in LRS:
        t = time.time(); _, cv = train(XL[Ff], Yl[Ff], lr, EPA, XL[Hh], Yl[Hh].astype(np.uint8)); curves[str(lr)] = cv
        for ep, m in cv.items(): grid[(lr, ep)] = m
        print(f"[P3] lr={lr}: best epoch {max(cv, key=cv.get)} hold {max(cv.values()):.2f} ({time.time() - t:.0f}s)", flush=True)
    b = max(grid, key=grid.get); fh, _ = train(XL[Ff], Yl[Ff], b[0], EPA, stop=b[1]); fa, _ = train(XL, Yl, b[0], EPA, stop=b[1])
    hz = fh(XL[Hh]); zP = (hz.mean(0), hz.std(0) + 1e-8); zPh = (hz - zP[0]) / zP[1]; Yh_ = YL[Hh].astype(np.uint8)
    gb2 = {x: mAP(np.maximum(zPh, zLh + x), Yh_) for x in B_GRID}; bLP = max(gb2, key=gb2.get); ga2 = {x: mAP(zPh + x * zLh, Yh_) for x in A_GRID}; aLP = max(ga2, key=ga2.get)
    lpv = fa(FV.astype(np.float32)); zl = (lpv - zP[0]) / zP[1]
    SC6 = {"(2) G": SC["(2) G"], "LP-G": lpv, "(4) L": SC["(4) L"], "S": SC["S"], "U4": SC["U4"], "S[LP]": zl + aLP * zL, "U4[LP]": np.maximum(zl, zL + bLP)}
    RES["P3"]["selected"] = {"lr": b[0], "wd": 0.0, "epoch": b[1], "hold_mAP": grid[b], "U4[LP]_b": bLP, "S[LP]_alpha": aLP, "curves": curves}
    np.savez_compressed(f"{WORK}/run6_o365_{BACKBONE}_lpg_eval.npz", LP_G=lpv.astype(np.float32), z_LP=zl.astype(np.float16), image_id=EVAL)
    St6 = {m: torch.tensor(s[:, COLS], dtype=torch.float32, device=dv) for m, s in SC6.items()}
    RES["P3"]["table"] = {m: {g: (lambda a: float(a[~torch.isnan(a)].mean() * 100))(ap_gpu(s, Yt_, Mt[g])[0]) for g in GR} for m, s in St6.items()}
    for m, v in RES["P3"]["table"].items(): print(f"[P3] {m:8s} " + " ".join(f"{g}:{v[g]:6.2f}" for g in GR), flush=True)
with guard("P3_bootstrap"):   # weighted paired bootstrap (Run 4/5) over the evaluation images, evaluated classes only
    NBB = 1000 if not DRYRUN else 20; pairs = [("LP-G", "(2) G"), ("U4[LP]", "LP-G"), ("S[LP]", "LP-G"), ("U4[LP]", "S[LP]"), ("U4", "LP-G")]; need = sorted({m for p in pairs for m in p})
    ORD = {m: torch.argsort(-St6[m], dim=0, stable=True) for m in need}; YO = {m: torch.gather(Yt_, 0, o).double() for m, o in ORD.items()}
    VO = {(m, g): torch.gather(Mt[g], 0, o).double() for m, o in ORD.items() for g in GR}; Nn = len(Yt_)
    def apw(w, m, g):
        ww = w[ORD[m]] * VO[(m, g)]; wy = ww * YO[m]; Bb = ww.cumsum(0) - ww; Ab = wy.cumsum(0) - wy; acc = torch.zeros_like(ww)
        for j in range(1, int(wy.max().item()) + 1): acc += torch.where(wy >= j, (Ab + j) / (Bb + j), torch.zeros_like(ww))
        npos = wy.sum(0); a = acc.sum(0) / npos.clamp(min=1e-12); a[(npos == 0) | (npos == ww.sum(0))] = float("nan"); return a
    one = torch.ones(Nn, dtype=torch.float64, device=dv); chk = max(abs(float(torch.nanmean(apw(one, "U4", g))) * 100 - RES["P3"]["table"]["U4"][g]) for g in GR)
    RES["checks"]["boot_identity"] = chk; assert chk < 1e-3, chk
    out = {p: {g: np.zeros(NBB) for g in GR} for p in pairs}; gen = np.random.RandomState(0)
    for bi in range(NBB):
        w = torch.tensor(np.bincount(gen.randint(0, Nn, Nn), minlength=Nn), dtype=torch.float64, device=dv)
        for g in GR:
            cache = {m: float(torch.nanmean(apw(w, m, g))) * 100 for m in need}
            for a_, b_ in pairs: out[(a_, b_)][g][bi] = cache[a_] - cache[b_]
    RES["P3"]["ci"] = {f"{a} - {b}": {g: [float(np.percentile(out[(a, b)][g], 2.5)), float(np.percentile(out[(a, b)][g], 97.5))] for g in GR} for a, b in pairs}
    d5 = RES["P3"]["table"]["LP-G"]["all"] - RES["P3"]["table"]["(2) G"]["all"]; RES["predictions"]["Q5"] = {"diff": d5, "pass": d5 <= 1.0}
    print("Q5: LP-G - G (all) on Objects365", round(d5, 2), "(<= +1.0) ->", "ĐÚNG" if d5 <= 1.0 else "SAI")
RES["seconds_run6"] = round(time.time() - T06, 1); RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save6(); print("status", RES["status"], RES["seconds_run6"], "s")
