# RUN 9 statistics worker (one process per GPU): backbone of worker_nb1.py (unchanged) -> raw 768-d patch tokens p and h = ReLU(p R_D) (R_D fixed:
# torch.Generator(device).manual_seed(0 * 100003 + D), as Run 7 / 8). Unnormalised sums, per image group g (B0-C10 first-appearance task for COCO; 0 for
# Objects365) and for the holdout and for all images (accumulated batch by batch, for the batch-vs-incremental comparison):
#   raw: nP, sum p, sum p p^T (fp64);  rp: sum h (fp64), sum h h^T (fp32 products, fp32 sums: 8192^2 accumulators);  class sums Y^T (per-image sums) and counts.
import os, sys
_d = os.path.dirname(os.path.abspath(__file__)); _src = open(f"{_d}/worker_nb1.py").read(); exec(_src[:_src.index('mode = job["mode"]; t0')])
t0 = time.time(); NPt = (S // model.patch_embed.patch_size[0]) ** 2; Dr = int(job["D"]); TIM = {"backbone": 0.0, "raw": 0.0, "rp": 0.0}
Y = torch.tensor(np.load(job["labels"]), dtype=torch.float64, device=dev); GR_ = np.load(job["groups"]).astype(int); HD = np.load(job["hold"]).astype(bool); C = Y.shape[1]; NG = int(job["n_groups"])
g = torch.Generator(device=dev).manual_seed(0 * 100003 + Dr); R = torch.randn(D, Dr, generator=g, device=dev)
z64 = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev); z32 = lambda *s: torch.zeros(*s, dtype=torch.float32, device=dev)
KEYS = [f"g{i}" for i in range(NG)] + ["hold", "all"]
A = {k: {"n": 0.0, "nP": 0.0, "s768": z64(D), "S768": z64(D, D), "sh": z64(Dr), "Sh": z32(Dr, Dr)} for k in KEYS}
CL = {k: {"c768": z64(C, D), "ch": z64(C, Dr), "cn": z64(C)} for k in ("hold", "all")}
def sync():
    if dev.type == "cuda": torch.cuda.synchronize()
r0 = 0
for i, datas in batches():
    t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); p = torch.cat([o[1] for o in outs]); sync(); TIM["backbone"] += time.time() - t
    b = p.shape[0]; gg = GR_[r0:r0 + b]; hh = HD[r0:r0 + b]; y = Y[r0:r0 + b]; r0 += b
    t = time.time(); ps = p.sum(1).double()
    for k, m in [(f"g{v}", gg == v) for v in np.unique(gg)] + [("hold", hh), ("all", np.ones(b, bool))]:
        if not m.any(): continue
        mt = torch.tensor(m, device=dev); X = p[mt].reshape(-1, D); a = A[k]; a["n"] += int(m.sum()); a["nP"] += X.shape[0]; a["s768"] += ps[mt].sum(0); a["S768"] += (X.T @ X).double()
    for k, m in (("hold", hh), ("all", np.ones(b, bool))):
        if m.any(): mt = torch.tensor(m, device=dev); CL[k]["c768"] += y[mt].T @ ps[mt]; CL[k]["cn"] += y[mt].sum(0)
    sync(); TIM["raw"] += time.time() - t; t = time.time()
    h = torch.relu(p.reshape(-1, D) @ R).view(b, NPt, Dr); hs = h.sum(1).double()
    for v in np.unique(gg):   # one product per (group, holdout) subset, added to its group, to the holdout and to "all"
        for hv in (False, True):
            m = (gg == v) & (hh == hv)
            if not m.any(): continue
            mt = torch.tensor(m, device=dev); Hm = h[mt].reshape(-1, Dr); P_ = Hm.T @ Hm; sm = hs[mt].sum(0)
            for k in [f"g{v}", "all"] + (["hold"] if hv else []): A[k]["Sh"] += P_; A[k]["sh"] += sm
            del Hm, P_
    for k, m in (("hold", hh), ("all", np.ones(b, bool))):
        if m.any(): mt = torch.tensor(m, device=dev); CL[k]["ch"] += y[mt].T @ hs[mt]
    del h; sync(); TIM["rp"] += time.time() - t; STATS["images"] += b
    if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
assert r0 == len(GR_)
out = {}
for k, a in A.items():
    for kk, v in a.items(): out[f"{k}|{kk}"] = v.cpu().numpy() if torch.is_tensor(v) else np.array(v)
for k, c in CL.items():
    for kk, v in c.items(): out[f"{k}|{kk}"] = v.cpu().numpy()
np.savez(job["out"] + ".npz", **out); STATS["seconds"] = round(time.time() - t0, 1); STATS["timing_s"] = {k: round(v, 1) for k, v in TIM.items()}
STATS["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0; STATS["accumulator_bytes"] = int(sum(v.nbytes for v in out.values()))
json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
