# RUN 8 GPU worker (one process per GPU). Model, decoding, preprocessing (448x448 stretch) and tokens() are those of worker_nb1.py (executed up
# to its mode switch, unchanged). Modes:
#  "stats": pass 1 over learning images. Sums in fp64 of raw 768-d patches p: nP, sum p, sum p p^T, class sums Y^T (per-image patch sums), class counts;
#           and for each D in job["rp"]: h = ReLU(p R_D) with R_D ~ N(0,1) (768 x D, torch.Generator(device).manual_seed(0 * 100003 + D), as Run 7):
#           sum h, sum h h^T, Y^T (per-image sums of h). Also the CLS of every image (fp16, for the consistency check with the stored features).
#  "score": pass 2 over evaluation images. For each projection ("pca0", "pca1", "raw", "rp<D>") the patch features are computed once and multiplied by
#           the concatenated weight columns of every level / eps; image score = mean of the top-k patch scores, k in {1, 3}. Only the scores are written.
import os, sys
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker_nb1.py")).read(); exec(_src[:_src.index('mode = job["mode"]; t0')])
mode = job["mode"]; t0 = time.time(); NPt = (S // model.patch_embed.patch_size[0]) ** 2; TIM = {}; cls_out = []
def tick(k, t): TIM[k] = TIM.get(k, 0.0) + (time.time() - t)
def sync():
    if dev.type == "cuda": torch.cuda.synchronize()
def rp(d):
    g = torch.Generator(device=dev).manual_seed(0 * 100003 + d); return torch.randn(D, d, generator=g, device=dev)
if mode == "stats":
    Y = torch.tensor(np.load(job["labels"]), dtype=torch.float64, device=dev); C = Y.shape[1]; r0 = 0
    st = {"nP": 0.0, "n": 0, "sp": torch.zeros(D, dtype=torch.float64, device=dev), "spp": torch.zeros(D, D, dtype=torch.float64, device=dev),
          "cps": torch.zeros(C, D, dtype=torch.float64, device=dev), "cn": torch.zeros(C, dtype=torch.float64, device=dev)}
    RPS = {d: rp(d) for d in job["rp"]}
    for d in job["rp"]: st.update({f"sh{d}": torch.zeros(d, dtype=torch.float64, device=dev), f"shh{d}": torch.zeros(d, d, dtype=torch.float64, device=dev), f"cph{d}": torch.zeros(C, d, dtype=torch.float64, device=dev)})
    for i, datas in batches():
        t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); sync(); tick("backbone", t)
        b = p.shape[0]; y = Y[r0:r0 + b]; r0 += b; cls_out.append(c.half().cpu().numpy())
        t = time.time(); P = p.reshape(-1, D); ps = p.sum(1).double()
        st["nP"] += float(P.shape[0]); st["n"] += b; st["sp"] += ps.sum(0); st["spp"] += (P.T @ P).double(); st["cps"] += y.T @ ps; st["cn"] += y.sum(0); sync(); tick("stats_768", t)
        for d, R in RPS.items():
            t = time.time(); h = torch.relu(P @ R); hs = h.view(b, NPt, d).sum(1).double()
            st[f"sh{d}"] += hs.sum(0); st[f"shh{d}"] += (h.T @ h).double(); st[f"cph{d}"] += y.T @ hs; del h; sync(); tick(f"stats_rp{d}", t)
        STATS["images"] += b
        if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    assert r0 == len(Y)
    np.savez(job["out"] + ".npz", **{k: (v.cpu().numpy() if torch.is_tensor(v) else np.array(v)) for k, v in st.items()}, cls=np.concatenate(cls_out))
elif mode == "score":
    H = np.load(job["heads"]); PRE = list(job["pre"]); TOPK = 3
    Wt = {k: torch.tensor(H[f"W_{k}"], dtype=torch.float32, device=dev) for k in PRE}
    PJ = {k: (torch.tensor(H[f"mu_{k}"], dtype=torch.float32, device=dev), torch.tensor(H[f"P_{k}"], dtype=torch.float32, device=dev)) for k in PRE if k.startswith("pca")}
    RPS = {k: rp(int(k[2:])) for k in PRE if k.startswith("rp")}
    out = {(k, kk): np.lib.format.open_memmap(f"{job['out']}_{k}_k{kk}.npy", mode="w+", dtype=np.float32, shape=(len(files), Wt[k].shape[1])) for k in PRE for kk in (1, 3)}; r0 = 0
    for i, datas in batches():
        t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); sync(); tick("backbone", t)
        b = p.shape[0]; cls_out.append(c.half().cpu().numpy())
        for k in PRE:
            t = time.time()
            if k in PJ: f = (p - PJ[k][0]) @ PJ[k][1]
            elif k == "raw": f = p
            else: f = torch.relu(p @ RPS[k])
            top = (f @ Wt[k]).topk(TOPK, dim=1).values; del f
            out[(k, 1)][r0:r0 + b] = top[:, 0].cpu().numpy(); out[(k, 3)][r0:r0 + b] = top.mean(1).cpu().numpy(); sync(); tick(f"score_{k}", t)
        r0 += b; STATS["images"] += b
        if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    for v in out.values(): v.flush()
    np.save(job["out"] + "_cls.npy", np.concatenate(cls_out))
STATS["seconds"] = round(time.time() - t0, 1); STATS["timing_s"] = {k: round(v, 1) for k, v in TIM.items()}
STATS["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0
json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
