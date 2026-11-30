# NB7: unused val2014 (30,137 images), 448 px, scored ONCE with the FINAL continual states frozen by NB6 (both protocols)
# and the references A (one-shot) and B (oracle). All L heads are applied inside one extraction pass; nothing refitted.
import csv, pickle, pandas as pd
from lib_nb2 import platt_apply
WORKER = os.path.join(WORK, "worker_nb1.py"); NAME, KW = BACKBONES[BACKBONE]
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if BACKBONE == "dino" else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
def run_workers(mode, files, tag, extra=None, ngpu=N_GPU):
    parts = np.array_split(np.arange(len(files)), ngpu); procs, jobs = [], []
    for g, idx in enumerate(parts):
        if len(idx) == 0: continue
        fl = f"{WORK}/_files_{tag}_{g}.json"; json.dump([str(files[i]) for i in idx], open(fl, "w"))
        job = dict(mode=mode, model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, files=fl, tag=f"{tag}:g{g}", out=f"{WORK}/_out_{tag}_{g}.json", row0=int(idx[0]), ibot_url=globals().get("IBOT_URL"), fp32=BACKBONE in globals().get("FP32_BACKBONES", set()), **(extra or {}))
        jf = f"{WORK}/_job_{tag}_{g}.json"; json.dump(job, open(jf, "w")); jobs.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, WORKER, jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(rc == 0 for rc in rcs), f"{tag}: worker rc {rcs}"
    for j in jobs: RES["workers"][j["tag"]] = json.load(open(j["out"] + ".stats.json"))
def find_in_input(pattern):
    c = sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True)); assert c, f"{pattern} not found under {INPUT}"; return c[0]
with guard("inputs"):
    PCA_F = find_in_input(f"feats_{BACKBONE}/pca.npz"); FS = pickle.load(open(find_in_input(f"cl_frozen_{BACKBONE}/final_state.pkl"), "rb"))
    old_meta = np.load(os.path.join(os.path.dirname(PCA_F), "meta.npz")); inter = np.intersect1d(old_meta["val_image_id"], META["val_image_id"])
    RES["checks"]["unused_val"] = {"n_images": int(len(META["val_files"])), "overlap_with_old_val": int(len(inter)), "old_val": int(len(old_meta["val_image_id"])), "eligible": RES["data"]["val"]["eligible"]}
    print("unused val:", RES["checks"]["unused_val"], "| frozen states:", list(FS))
    assert len(inter) == 0 and len(META["val_files"]) + len(old_meta["val_image_id"]) == RES["data"]["val"]["eligible"]
assert "inputs" not in FAILED, "inputs: stop"
dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
KEYS = list(FS)
def gpred(g, F): return ((F - torch.tensor(g["mu"], device=dv)) @ torch.tensor(g["W"], device=dv) + torch.tensor(g["yb"], device=dv)).cpu().numpy()
with guard("frozen_reproduces_nb6"):
    fd = os.path.dirname(PCA_F)
    Fo = torch.tensor(np.concatenate([np.load(f"{fd}/val_cls.npy", mmap_mode="r")[:500], np.load(f"{fd}/val_meanpatch.npy", mmap_mode="r")[:500]], 1), dtype=torch.float64, device=dv)
    Po = torch.tensor(np.load(f"{fd}/val_patch_pca.npy", mmap_mode="r")[:500], dtype=torch.float32, device=dv); errs = {}
    rel = lambda a, b: float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
    for k in KEYS:
        st = FS[k]; e = {v: rel(gpred(g, Fo), st["check500"][v]) for v, g in st["G"].items()}
        e["L"] = rel((Po @ torch.tensor(st["WL"], device=dv)).topk(int(st["L_k"]), dim=1).values.mean(1).cpu().numpy(), st["check500"]["L"]); errs[k] = e
    RES["checks"]["frozen_reproduces_nb6"] = errs; mx = max(max(e.values()) for e in errs.values()); print("frozen states vs NB6 scores on 500 old-val images, max rel. error:", mx)
    assert mx < 1e-3, errs
    del Fo, Po
assert "frozen_reproduces_nb6" not in FAILED, "frozen check failed: stop"
with guard("selfcheck"):
    j = run_workers("check", META["val_files"][:16], "check", ngpu=1)
    ck = json.load(open(f"{WORK}/_out_check_0.json")); ck["pass"] = ck["fp16_vs_fp32_cls_cos_min"] > 0.995 and ck["gpu_vs_pil_preproc_cls_cos_min"] > 0.98
    RES["checks"]["selfcheck"] = ck; print("selfcheck", ck); assert ck["pass"]
assert "selfcheck" not in FAILED, "self-check failed: stop"
D, NP = ck["dim"], ck["n_patches"]
with guard("extract_score"):
    N = len(META["val_files"]); C = META["val_labels"].shape[1]; H = len(KEYS)
    np.savez(f"{WORK}/_lheads.npz", W=np.stack([FS[k]["WL"] for k in KEYS]), b=np.zeros((H, C)), k=np.array([int(FS[k]["L_k"]) for k in KEYS]),
             d=np.array([FS[k]["WL"].shape[0]] * H))
    mmp = {"cls": f"{OUT}/val_cls.npy", "meanpatch": f"{OUT}/val_meanpatch.npy", "lscore": f"{OUT}/val_lscore.npy"}
    shp = {"cls": ((N, D), np.float16), "meanpatch": ((N, D), np.float16), "lscore": ((H, N, C), np.float32)}
    for k, f in mmp.items():
        a = np.lib.format.open_memmap(f, mode="w+", dtype=shp[k][1], shape=shp[k][0]); a[:] = np.nan; a.flush(); del a
    run_workers("extract", META["val_files"], "ext_val", extra={"pca": PCA_F, "mm": mmp, "lheads": f"{WORK}/_lheads.npz"})
    for k, f in mmp.items():
        nanr = int(np.isnan(np.asarray(np.load(f, mmap_mode="r"), dtype=np.float32)).any(axis=-1).sum()); assert nanr == 0, (k, nanr)
assert "extract_score" not in FAILED, "extraction failed: stop"

F_ = torch.tensor(np.concatenate([np.load(mmp["cls"]), np.load(mmp["meanpatch"])], 1), dtype=torch.float64, device=dv); LS = np.load(mmp["lscore"])
Lv = META["val_labels"].astype(bool); AREA = META["val_maxarea"]; LARG = META["val_largest_cls"]
z = lambda x, st: (x - np.array(st[0])) / np.array(st[1])
GN = {"naive": "G-naive", "pl0.7": "G-pl-0.7", "plT": "G-pl-tuned"}
SC = {}   # SC[(protocol, method)][seed]
with guard("score_frozen"):
    for i, k in enumerate(KEYS):
        st = FS[k]; part = k.split("|"); L_ = LS[i]
        if part[0] == "A":
            prots, seed, tag = list(PROTOCOLS), int(part[1]), "A one-shot"
        else:
            prots, seed, tag = [part[0]], int(part[2]), ("B oracle" if part[1] == "B" else None)
        for prot in prots:
            if tag:
                g = gpred(st["G"]["oracle"], F_); zm = st["zstats_main"]
                M_ = {f"{tag}: G": g, f"{tag}: L": L_, f"{tag}: U4": np.maximum(z(g, zm["oracle"]), z(L_, zm["L"]) + st["b_main"]["oracle"])}
            else:
                G_ = {v: gpred(st["G"][v], F_) for v in GN}; zm, zf = st["zstats_main"], st["zstats_frz"]
                M_ = {"L-cl": L_, **{GN[v]: G_[v] for v in GN}}
                for v in GN: M_[f"U4-cl[{GN[v]}]"] = np.maximum(z(G_[v], zm[v]), z(L_, zm["L"]) + st["b_main"][v])
                for v in ["pl0.7", "plT"]:
                    M_[f"U4-cl[{GN[v]}|N-frz]"] = np.maximum(z(G_[v], zf[v]), z(L_, zf["L"]) + st["b_main"][v])
                    M_[f"U4-cl[{GN[v]}|b-re]"] = np.maximum(z(G_[v], zm[v]), z(L_, zm["L"]) + st["b_re"][v])
            for m, s in M_.items(): SC.setdefault((prot, m), {})[seed] = s.astype(np.float32)
    NB4F = sorted(glob.glob(f"{INPUT}/**/frozen_{BACKBONE}/frozen.json", recursive=True))
    if NB4F:   # non-continual models frozen in NB4: (1) CLS ridge, (2) = G, (4) = L (= reference A's L head), S, U4
        FR4 = json.load(open(NB4F[0]))
        for i, k in enumerate(KEYS):
            if not k.startswith("A|"): continue
            seed = int(k.split("|")[1]); f4 = dict(np.load(f"{os.path.dirname(NB4F[0])}/frozen_seed{seed}.npz")); L_ = LS[i]
            def rp(n, Fm): return ((Fm - torch.tensor(f4[f"{n}|mx"], device=dv)) @ torch.tensor(f4[f"{n}|W"], device=dv) + torch.tensor(f4[f"{n}|my"], device=dv)).cpu().numpy()
            c1 = rp("1_cls", F_[:, :F_.shape[1] // 2].float()); g2 = rp(FR4["G"], F_.float()); zg = (g2 - f4[f"{FR4['G']}|zmu"]) / f4[f"{FR4['G']}|zsd"]
            zl = (L_ - f4[f"{FR4['L']}|zmu"]) / f4[f"{FR4['L']}|zsd"]
            nm = {"NB4 (1) CLS ridge": c1, "NB4 (2) G": g2, "NB4 (4) L": L_, "NB4 S": zg + float(f4["S_alpha"]) * zl, "NB4 U4": np.maximum(zg, zl + float(f4["U4_b"]))}
            for prot in PROTOCOLS:
                for m, s in nm.items(): SC.setdefault((prot, m), {})[seed] = s.astype(np.float32)
from lib_nb2 import ap_per_class
GR = ["area_small", "area_medium", "area_large", "not_largest", "all"]
pos = Lv; neg = ~pos
VAL = {"area_small": neg | (pos & (AREA < 32 ** 2)), "area_medium": neg | (pos & (AREA >= 32 ** 2) & (AREA < 96 ** 2)), "area_large": neg | (pos & (AREA >= 96 ** 2)),
       "not_largest": neg | (pos & (LARG[:, None] != np.arange(Lv.shape[1])[None])), "all": None}
ROWS = []
with guard("evaluate"):
    for (prot, m), d in SC.items():
        for seed, s in d.items():
            for g in GR:
                ap = ap_per_class(s, Lv, VAL[g]); ROWS.append({"protocol": prot, "method": m, "seed": seed, "group": g, "mAP": float(np.nanmean(ap) * 100), "n_classes": int((~np.isnan(ap)).sum())})
DF_ = pd.DataFrame(ROWS); DF_.to_csv(f"{WORK}/nb7_{BACKBONE}_unused_val_per_seed.csv", index=False)
AGG = DF_.groupby(["protocol", "method", "group"])["mAP"].agg(["mean", "std"]).reset_index(); AGG.to_csv(f"{WORK}/nb7_{BACKBONE}_unused_val.csv", index=False)
ps = lambda prot, m, g: DF_[(DF_.protocol == prot) & (DF_.method == m) & (DF_.group == g)].sort_values("seed")["mAP"].to_numpy()
P2T = {"area_small": 2.0, "area_medium": 3.0, "all": 1.4, "area_large": -0.5}
with guard("predictions"):
    for prot in PROTOCOLS:
        print(f"\n===== {prot}{' (cấu hình suy ra)' if prot == 'B0-C10' else ''}: unused val ({len(Lv)} images), final state, mean ± SD over seeds")
        for m in sorted(DF_[DF_.protocol == prot].method.unique()):
            print(f"   {m:28s} " + " ".join(f"{g}:{ps(prot, m, g).mean():6.2f}±{ps(prot, m, g).std(ddof=1):.2f}" for g in GR))
        for u in ["G-pl-0.7", "G-pl-tuned"]:                     # P2: U4-cl (built on G-pl-u) vs BOTH G-pl baselines
            ok = True; det = {}
            for base in ["G-pl-0.7", "G-pl-tuned"]:
                for g, thr in P2T.items():
                    d = ps(prot, f"U4-cl[{u}]", g) - ps(prot, base, g); det[f"vs {base}|{g}"] = [float(d.mean()), float(d.std(ddof=1)), thr, bool(d.mean() >= thr)]; ok &= d.mean() >= thr
            RES.setdefault("P2", {})[f"{prot}|U4-cl[{u}]"] = {"pass": bool(ok), "detail": det}
            print(f"   P2 [{prot}] U4-cl[{u}] vs both G-pl (kiểu L3A): {'ĐẠT' if ok else 'KHÔNG ĐẠT'}")
            for kk, v in det.items(): print(f"        {kk:28s} {v[0]:+.2f}±{v[1]:.2f}  need >= {v[2]:+.1f}  {'ĐẠT' if v[3] else 'KHÔNG ĐẠT'}")
        for base in ["G-pl-0.7", "G-pl-tuned"]:                  # P3: U4-cl with G-naive still beats G-pl on small and medium
            d = {g: ps(prot, "U4-cl[G-naive]", g) - ps(prot, base, g) for g in ["area_small", "area_medium"]}; ok = all(x.mean() > 0 for x in d.values())
            RES.setdefault("P3", {})[f"{prot}|vs {base}"] = {"pass": bool(ok), "detail": {g: [float(x.mean()), float(x.std(ddof=1))] for g, x in d.items()}}
            print(f"   P3 [{prot}] U4-cl[G-naive] - {base}: " + " ".join(f"{g}:{x.mean():+.2f}±{x.std(ddof=1):.2f}" for g, x in d.items()) + f" -> {'ĐÚNG' if ok else 'SAI'}")
        print("   loss due to continual on unused val (reference B - continual):")
        for m, ref in [("G-naive", "B oracle: G"), ("G-pl-0.7", "B oracle: G"), ("G-pl-tuned", "B oracle: G"), ("L-cl", "B oracle: L"), ("U4-cl[G-pl-0.7]", "B oracle: U4"), ("U4-cl[G-pl-tuned]", "B oracle: U4"), ("U4-cl[G-naive]", "B oracle: U4")]:
            d = {g: ps(prot, ref, g) - ps(prot, m, g) for g in GR}; RES.setdefault("loss_vs_B_unused", {})[f"{prot}|{m}"] = {g: float(x.mean()) for g, x in d.items()}
            print(f"     {m:20s} " + " ".join(f"{g}:{x.mean():+.2f}" for g, x in d.items()))
        print("   A - B (duplicated images) on unused val: " + " ".join(f"{h}|{g}:{(ps(prot, f'A one-shot: {h}', g) - ps(prot, f'B oracle: {h}', g)).mean():+.2f}" for h in ["G", "L", "U4"] for g in ["all", "area_small"]))
with guard("prediction_non_cl"):   # wave 2: U4 vs (2), non-continual NB4 models, unused val
    P = list(PROTOCOLS)[0]
    if (P, "NB4 U4") in SC:
        TH = {"area_small": (3.0, ">= +3"), "area_medium": (2.0, ">= +2"), "all": (2.0, ">= +2"), "area_large": (-0.5, ">= -0.5")}; det = {}
        for g, (thr, txt) in TH.items():
            d = ps(P, "NB4 U4", g) - ps(P, "NB4 (2) G", g); det[g] = [float(d.mean()), float(d.std(ddof=1)), txt, bool(d.mean() >= thr)]
        RES["P_nonCL_U4_vs_2"] = {"pass": all(v[3] for v in det.values()), "detail": det}
        print("PREDICTION (non-continual) U4 - (2) on unused val:", "ĐẠT" if RES["P_nonCL_U4_vs_2"]["pass"] else "KHÔNG ĐẠT", det)
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
