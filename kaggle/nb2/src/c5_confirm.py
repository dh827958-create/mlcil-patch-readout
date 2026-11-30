# NB5: confirmation on UNUSED val2014 (complement of the seed-0 10k subset), 448 px. Scored exactly once with the models,
# normalisations and parameters frozen in NB4: nothing is refitted or re-selected here. Patch tokens are NOT stored:
# the frozen local heads L (one per seed) are applied inside the extraction worker.
import csv
from lib_nb2 import mAP, make_groups, evaluate, prec_at_recall, platt_apply
WORKER = os.path.join(WORK, "worker_nb1.py")
NAME, KW = BACKBONES[BACKBONE]
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if BACKBONE == "dino" else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
def run_workers(mode, files, tag, extra=None, ngpu=N_GPU):
    parts = np.array_split(np.arange(len(files)), ngpu); procs, jobs = [], []
    for g, idx in enumerate(parts):
        if len(idx) == 0: continue
        fl = f"{WORK}/_files_{tag}_{g}.json"; json.dump([str(files[i]) for i in idx], open(fl, "w"))
        job = dict(mode=mode, model=NAME, kw=KW, dryrun=DRYRUN, img_size=IMG_SIZE, batch=BATCH, files=fl, tag=f"{tag}:g{g}",
                   out=f"{WORK}/_out_{tag}_{g}.json", row0=int(idx[0]), **(extra or {}))
        jf = f"{WORK}/_job_{tag}_{g}.json"; json.dump(job, open(jf, "w")); jobs.append(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        p = subprocess.Popen([sys.executable, WORKER, jf], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=lambda p=p: [print(l, end="", flush=True) for l in p.stdout], daemon=True).start(); procs.append(p)
    rcs = [p.wait() for p in procs]; time.sleep(1); assert all(rc == 0 for rc in rcs), f"{tag}: worker rc {rcs}"
    for j in jobs: RES["workers"][j["tag"]] = json.load(open(j["out"] + ".stats.json"))
    return jobs

def find_in_input(pattern):
    c = [f for f in sorted(glob.glob(f"{INPUT}/**/{pattern}", recursive=True))]; assert c, f"{pattern} not found under {INPUT}"; return c[0]
with guard("inputs"):
    PCA_F = find_in_input(f"feats_{BACKBONE}/pca.npz"); FJ = find_in_input(f"frozen_{BACKBONE}/frozen.json")
    FR = json.load(open(FJ)); SEEDS_ = FR["seeds"]; FZ = {s: dict(np.load(f"{os.path.dirname(FJ)}/frozen_seed{s}.npz")) for s in SEEDS_}
    old_meta = np.load(os.path.join(os.path.dirname(PCA_F), "meta.npz"))
    inter = np.intersect1d(old_meta["val_image_id"], META["val_image_id"])
    RES["checks"]["unused_val"] = {"n_images": int(len(META["val_files"])), "overlap_with_old_val": int(len(inter)),
                                   "old_val": int(len(old_meta["val_image_id"])), "eligible": RES["data"]["val"]["eligible"]}
    print("unused val:", RES["checks"]["unused_val"], "frozen:", FJ, "PCA:", PCA_F)
    assert len(inter) == 0, "unused val overlaps the old val subset"
    assert len(inter) + len(META["val_files"]) + len(old_meta["val_image_id"]) == RES["data"]["val"]["eligible"]
    assert np.load(PCA_F)["W"].shape[1] == FR["patch_dim"] or FR["patch_dim"] <= np.load(PCA_F)["W"].shape[1]
assert "inputs" not in FAILED, "inputs: stop"

with guard("frozen_reproduces_nb4"):
    # the frozen G and L, re-applied here to 500 OLD-val images (features from NB1-448), must give NB4's scores
    dv = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu"); fd = os.path.dirname(PCA_F); GHn, LHn = FR["G"], FR["L"]
    Xo = torch.tensor(np.load(f"{fd}/val_cls.npy", mmap_mode="r")[:500], dtype=torch.float32, device=dv)
    Mo = torch.tensor(np.load(f"{fd}/val_meanpatch.npy", mmap_mode="r")[:500], dtype=torch.float32, device=dv)
    Po = torch.tensor(np.load(f"{fd}/val_patch_pca.npy", mmap_mode="r")[:500], dtype=torch.float32, device=dv); errs = {}
    for s in SEEDS_:
        fz = FZ[s]; t = lambda k: torch.tensor(fz[k], device=dv)
        g = ((torch.cat([Xo, Mo], 1) - t(f"{GHn}|mx")) @ t(f"{GHn}|W") + t(f"{GHn}|my")).cpu().numpy()
        d_, k_ = int(fz[f"{LHn}|d"]), int(fz[f"{LHn}|k"]); l = (Po[:, :, :d_] @ t(f"{LHn}|W") + t(f"{LHn}|b")).topk(k_, dim=1).values.mean(1).cpu().numpy()
        rel = lambda a, b: float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
        errs[s] = {"G": rel(g, fz["check_G_val500"]), "L": rel(l, fz["check_L_val500"])}
    RES["checks"]["frozen_reproduces_nb4"] = errs; print("frozen models vs NB4 scores (max rel. error):", errs)
    assert all(v["G"] < 1e-3 and v["L"] < 1e-3 for v in errs.values()), "frozen models do not reproduce NB4"
    del Xo, Mo, Po
assert "frozen_reproduces_nb4" not in FAILED, "frozen check failed: stop"

with guard("selfcheck"):
    j = run_workers("check", META["val_files"][:16], "check", ngpu=1)[0]
    ck = json.load(open(j["out"])); ck["pass"] = ck["fp16_vs_fp32_cls_cos_min"] > 0.995 and ck["gpu_vs_pil_preproc_cls_cos_min"] > 0.98
    RES["checks"]["selfcheck"] = ck; print("selfcheck", ck); assert ck["pass"]
assert "selfcheck" not in FAILED, "self-check failed: stop"
D, NP = ck["dim"], ck["n_patches"]; GH, LH = FR["G"], FR["L"]

with guard("extract_score"):
    N = len(META["val_files"]); C = META["val_labels"].shape[1]
    np.savez(f"{WORK}/_lheads.npz", W=np.stack([FZ[s][f"{LH}|W"] for s in SEEDS_]), b=np.stack([FZ[s][f"{LH}|b"] for s in SEEDS_]),
             k=np.array([int(FZ[s][f"{LH}|k"]) for s in SEEDS_]), d=np.array([int(FZ[s][f"{LH}|d"]) for s in SEEDS_]))
    mmp = {"cls": f"{OUT}/val_cls.npy", "meanpatch": f"{OUT}/val_meanpatch.npy", "lscore": f"{OUT}/val_lscore.npy"}
    shapes = {"cls": ((N, D), np.float16), "meanpatch": ((N, D), np.float16), "lscore": ((len(SEEDS_), N, C), np.float32)}
    for k, f in mmp.items():
        a = np.lib.format.open_memmap(f, mode="w+", dtype=shapes[k][1], shape=shapes[k][0]); a[:] = np.nan; a.flush(); del a
    run_workers("extract", META["val_files"], "ext_val", extra={"pca": PCA_F, "mm": mmp, "lheads": f"{WORK}/_lheads.npz"})
    for k, f in mmp.items():
        a = np.load(f, mmap_mode="r"); nanr = int(np.isnan(np.asarray(a, dtype=np.float32)).any(axis=-1).sum()); assert nanr == 0, (k, nanr)
assert "extract_score" not in FAILED, "extraction failed: stop"

# ---------- apply the frozen models once ----------
dev = torch.device("cuda:0" if torch.cuda.is_available() and not DRYRUN else "cpu")
X = torch.tensor(np.load(mmp["cls"]), dtype=torch.float32, device=dev); MPt = torch.tensor(np.load(mmp["meanpatch"]), dtype=torch.float32, device=dev)
LS = np.load(mmp["lscore"]); Lv = META["val_labels"]; SC = {}
def ridge(fz, n, F): return ((F - torch.tensor(fz[f"{n}|mx"], device=dev)) @ torch.tensor(fz[f"{n}|W"], device=dev) + torch.tensor(fz[f"{n}|my"], device=dev)).cpu().numpy()
with guard("score_frozen"):
    for i, s in enumerate(SEEDS_):
        fz = FZ[s]; raw = {}
        for n in FR["C1"]:
            F = X if n == "1_cls" else torch.relu(X @ torch.tensor(fz[f"{n}|R"], device=dev)); raw[n] = ridge(fz, n, F)
        raw[GH] = ridge(fz, GH, torch.cat([X, MPt], 1)); raw[LH] = LS[i]
        Z = {n: (v - fz[f"{n}|zmu"]) / fz[f"{n}|zsd"] for n, v in raw.items()}          # holdout statistics from NB4
        zG, zL = Z[GH], Z[LH]; pG = platt_apply(zG, fz["platt_G_a"], fz["platt_G_b"]); pL = platt_apply(zL, fz["platt_L_a"], fz["platt_L_b"])
        out = {n: raw[n] for n in FR["C1"]}
        out.update({"(2)": zG, "(4)": zL, "(6)": Z[str(fz["6_cls"])] + float(fz["6_alpha"]) * zL, "S_(2)+a*z(L)": zG + float(fz["S_alpha"]) * zL,
                    "U1_max_z": np.maximum(zG, zL), "U2_max_platt": np.maximum(pG, pL), "U3_noisy_or": 1 - (1 - pG) * (1 - pL),
                    "U4_max_z_bias": np.maximum(zG, zL + float(fz["U4_b"]))})
        for n, v in out.items(): SC.setdefault(n, {})[s] = v.astype(np.float32)
SEL = FR["selected_variant"]; SEEDS = SEEDS_
GROUPS = make_groups(Lv, META["val_nobj"], META["val_maxarea"], META["val_largest_cls"])
REPORT_G = ["area_small", "area_medium", "area_large", "not_largest", "all"]
METHODS = FR["C1"] + ["(2)", "(4)", "(6)", "S_(2)+a*z(L)", "U1_max_z", "U2_max_platt", "U3_noisy_or", "U4_max_z_bias"]
with guard("evaluate"):
    EV = {n: {s: evaluate(SC[n][s], Lv, GROUPS) for s in SEEDS} for n in METHODS}
    RES["n_classes"] = {g: EV["(2)"][SEEDS[0]][g]["n_classes"] for g in GROUPS}
def agg(n, g, met="mAP"):
    v = np.array([EV[n][s][g][met] for s in SEEDS]); return v.mean(), v.std(ddof=1), v
rows = [{"method": n + (" [chọn ở Phần A]" if n == SEL else ""), "group": g, "mAP": round(agg(n, g)[0], 2), "mAP_sd": round(agg(n, g)[1], 2),
         "AUROC": round(agg(n, g, "AUROC")[0], 2), "AUROC_sd": round(agg(n, g, "AUROC")[1], 2), "n_classes": RES["n_classes"][g],
         "per_seed_mAP": ";".join(f"{x:.3f}" for x in agg(n, g)[2])} for n in METHODS for g in GROUPS]
with open(f"{WORK}/nb5_{BACKBONE}_groups.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for met in ["mAP", "AUROC"]:
    print(f"\n{met} on UNUSED val ({len(Lv)} images), {BACKBONE} {IMG_SIZE}px, frozen models, mean ± SD over seeds; classes {RES['n_classes']}")
    print(f"{'method':22s} " + " ".join(f"{g:>16s}" for g in REPORT_G))
    for n in METHODS: print(f"{n + ('*' if n == SEL else ''):22s} " + " ".join(f"{agg(n, g, met)[0]:9.2f}±{agg(n, g, met)[1]:<5.2f}" for g in REPORT_G))
with guard("analysis"):
    A = {"gain_vs_2": {n: {g: [float((agg(n, g)[2] - agg("(2)", g)[2]).mean()), float((agg(n, g)[2] - agg("(2)", g)[2]).std(ddof=1))] for g in REPORT_G}
                       for n in ["(6)", "S_(2)+a*z(L)", "U1_max_z", "U2_max_platt", "U3_noisy_or", "U4_max_z_bias"]}}
    A["prec_at_recall"] = {f"{lab}@R{int(r * 100)}": [float(np.mean(v := [prec_at_recall(SC[n][s], Lv, r) for s in SEEDS])), float(np.std(v, ddof=1))]
                           for n, lab in [("(2)", "G"), ("(4)", "L"), (SEL, "selected")] for r in [0.5, 0.8]}
    RES["analysis"] = A; json.dump(A, open(f"{WORK}/nb5_{BACKBONE}_analysis.json", "w"), indent=1)
    print("\ngain vs (2) on unused val:", json.dumps({n: {g: round(v[0], 2) for g, v in d.items()} for n, d in A["gain_vs_2"].items()}))
    print("precision at recall:", {k: round(v[0], 2) for k, v in A["prec_at_recall"].items()})
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save_res(); print("status", RES["status"])
