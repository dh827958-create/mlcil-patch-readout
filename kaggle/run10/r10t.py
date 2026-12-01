# RUN 10, timing at the 9k level on the patches saved by the a9 notebook (no backbone run). Each method measured on its own, on ONE GPU (cuda:0):
#  AP: one training per learning rate (same code, data order and schedule as a9; holdout eval every 2 epochs timed apart);
#  L[V2 raw 768], L[V3 RP 4096], L[V3 RP 8192]: statistics over the fit images, closed-form solve for the 8 eps of the grid, holdout scoring (top-k, k in {1, 3}).
# Disk reads are excluded from the method times: the fit patches are read once (warm-up, timed apart); each method's GPU work is timed with CUDA synchronisation.
import os
_s = open(f"{os.environ.get('NB2_WORK', '/kaggle/working')}/r10.py").read()
exec(_s[:_s.index('if KIND in ("a9", "p2"):')].replace("LRS_AP = [1e-4, 3e-4, 1e-3];", "LRS_AP = list(LRS_ONE);"))
RES["timing"] = {}; T_ = RES["timing"]; cuda = dv.type == "cuda"; DEVS = DEVS[:1]
def sync():
    if cuda: torch.cuda.synchronize(dv)
loc = os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_a.npy", recursive=True))[0]); ST = Store([(loc, "a")]); Y = Ytr[ST.rows]; hm = HOLD[ST.rows]; F, Hh = np.where(~hm)[0], np.where(hm)[0]
T_["n_fit"], T_["n_hold"] = int(len(F)), int(len(Hh)); T_["gpu"] = torch.cuda.get_device_name(0) if cuda else "cpu"; T_["n_gpu_used"] = 1
with guard("warmup_read"):
    t = time.time(); [ST.patches(F[a:a + 256]) for a in range(0, len(F), 256)]; [ST.patches(Hh[a:a + 256]) for a in range(0, len(Hh), 256)]; T_["disk_read_fit_and_hold_s"] = round(time.time() - t, 1)
def stats(kind, D=None):
    """sums of one variant over the fit images; returns (sums, GPU seconds excluding disk reads)."""
    R = rp(D, dv) if D else None; d_ = D or DM; z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dv); a = {"nP": 0.0, "s": z(d_), "S": z(d_, d_), "c": z(C, d_), "cn": z(C)}; g = 0.0
    for b0 in range(0, len(F), 32):
        js = F[b0:b0 + 32]; pnp = ST.patches(js); sync(); t = time.time()
        p = torch.from_numpy(pnp).to(dv).float(); y = torch.tensor(Y[js], dtype=torch.float64, device=dv); X = p.reshape(-1, DM); b = len(js)
        h = X if R is None else torch.relu(X @ R); hs = h.view(b, NPI, d_).sum(1).double()
        a["nP"] += X.shape[0]; a["s"] += hs.sum(0); a["S"] += (h.T @ h).double(); a["c"] += y.T @ hs; a["cn"] += y.sum(0); del h, X, p; sync(); g += time.time() - t
    return a, g
def solve(a):
    sync(); t = time.time(); nP = a["nP"]; mu = a["s"] / nP; S = a["S"] / nP - torch.outer(mu, mu); dif = a["c"] / (NPI * a["cn"].clamp(min=1))[:, None] - mu[None]; W = lw(S, dif); sync(); return W, time.time() - t
def hold_score(W, D=None):
    R = rp(D, dv) if D else None; g = 0.0
    for b0 in range(0, len(Hh), 32):
        pnp = ST.patches(Hh[b0:b0 + 32]); sync(); t = time.time(); p = torch.from_numpy(pnp).to(dv).float(); f = p if R is None else torch.relu(p @ R)
        top = (f @ W.float()).topk(3, dim=1).values; _ = (top[:, 0].cpu(), top.mean(1).cpu()); sync(); g += time.time() - t
    return g
for nm, D in [("L[V2]", None), ("L[V3-4096]", 4096 if not DRYRUN else 64), ("L[V3-8192]", 8192 if not DRYRUN else 128)]:
    with guard(f"time_{nm}"):
        a, gs = stats(nm, D); W, gv = solve(a); gh = hold_score(W, D)
        T_[nm] = {"stats_gpu_s": round(gs, 2), "solve_8eps_gpu_s": round(gv, 2), "holdout_scoring_gpu_s": round(gh, 2), "accumulator_MB": round(8 * ((D or DM) ** 2 + (D or DM) + C * (D or DM)) / 1e6, 1),
                  "gpu_max_alloc_GB": round(torch.cuda.max_memory_allocated(dv) / 1e9, 2) if cuda else 0}
        print(nm, T_[nm], flush=True); del a, W; torch.cuda.empty_cache() if cuda else None; torch.cuda.reset_peak_memory_stats(dv) if cuda else None; save10()
for lr in [1e-4, 3e-4, 1e-3]:
    with guard(f"time_AP_{lr:g}"):
        LRS_ONE = [lr]; t = time.time(); train_ap(ST, F, Hh, Y); A = RES.pop("AP"); RES.pop("AP_params", None)
        T_[f"AP_lr{lr:g}"] = {"train_gpu_s": A["seconds_train"], "holdout_eval_gpu_s": A["seconds_holdout_eval"], "wall_s": round(time.time() - t, 1), "best_epoch": A["per_lr_best"][str(lr)]["epoch"],
                              "best_hold_mAP": A["per_lr_best"][str(lr)]["hold_mAP"], "gpu_max_alloc_GB": round(torch.cuda.max_memory_allocated(dv) / 1e9, 2) if cuda else 0}
        print("AP", lr, T_[f"AP_lr{lr:g}"], flush=True); torch.cuda.reset_peak_memory_stats(dv) if cuda else None; save10()
T_["note"] = "train_gpu_s includes the data transfer to the GPU, not the disk reads after warm-up (page cache); holdout eval every 2 epochs is timed apart"
for f in glob.glob(f"{WORK}/_*"):
    if os.path.isfile(f): os.remove(f)
RES["status"] = "OK" if not FAILED else "FAILED: " + ",".join(FAILED); save10(); print("status", RES["status"])
