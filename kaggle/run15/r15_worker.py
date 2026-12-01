# RUN 15 GPU worker (one process per GPU). Model / decoding / 448x448 stretch / tokens() of worker_nb1.py, unchanged; D = model width (768 or 1024).
#  "save":  raw patch tokens (fp16), CLS and mean patch (fp16) of the given images into rows [row0, row0 + n) of the parent's memmaps (as RUN 10).
#  "stats": sums over the given (fitting) images: raw p (fp64: nP, sum p, sum p p^T, class sums, counts) and, for each seed s, h = ReLU(p R_s) with
#           R_s = randn(D, Dr) from torch.Generator(device).manual_seed(s * 100003 + Dr) (seed 0 = the projection of Runs 7-12): sum h, sum h h^T (fp64), class sums;
#           CLS and mean patch of every image (fp16).
#  "score": scoring pass without saving patches: L heads (keys pca0 / raw / rp<Dr>s<seed>, every column of W, top-k mean k in {1, 3}), optional
#           attentive-probe logits (n_classes outputs), CLS and mean patch.
import os, sys
_d = os.path.dirname(os.path.abspath(__file__)); _src = open(f"{_d}/worker_nb1.py").read(); exec(_src[:_src.index('mode = job["mode"]; t0')]); exec(open(f"{_d}/r10_ap.py").read())
mode = job["mode"]; t0 = time.time(); TIM = {}; NPt = (S // model.patch_embed.patch_size[0]) ** 2
def tick(k, t):
    if dev.type == "cuda": torch.cuda.synchronize()
    TIM[k] = TIM.get(k, 0.0) + time.time() - t
def rproj(dr, seed): g = torch.Generator(device=dev).manual_seed(int(seed) * 100003 + int(dr)); return torch.randn(D, int(dr), generator=g, device=dev)
def rpkey(k): a, b = k[2:].split("s"); return int(a), int(b)
if mode == "save":
    MP, MC, MM = (np.load(job[k], mmap_mode="r+") for k in ("mm_patch", "mm_cls", "mm_mp")); r0 = job["row0"]; bad = 0
    for i, datas in batches():
        t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); tick("backbone", t)
        t = time.time(); a = r0 + i; b = len(p); p16 = p.half(); bad += int((~torch.isfinite(p16)).sum())
        MP[a:a + b] = p16.cpu().numpy(); MC[a:a + b] = c.half().cpu().numpy(); MM[a:a + b] = p.mean(1).half().cpu().numpy(); tick("write", t); STATS["images"] += b
        if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    for m in (MP, MC, MM): m.flush()
    STATS["nonfinite_fp16"] = bad; assert bad == 0, "non-finite fp16 patches"
elif mode == "stats":
    Y = torch.tensor(np.load(job["labels"]), dtype=torch.float64, device=dev); C = Y.shape[1]; Dr = int(job["D"]); SEEDS = list(job["seeds"]); r0 = 0
    z64 = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev); RS = {s: rproj(Dr, s) for s in SEEDS}
    st = {"nP": 0.0, "n": 0, "sp": z64(D), "spp": z64(D, D), "cps": z64(C, D), "cn": z64(C)}
    for s in SEEDS: st.update({f"sh{s}": z64(Dr), f"shh{s}": z64(Dr, Dr), f"cph{s}": z64(C, Dr)})
    CO = np.lib.format.open_memmap(f"{job['out']}_cls.npy", mode="w+", dtype=np.float16, shape=(len(files), D)); MO = np.lib.format.open_memmap(f"{job['out']}_mp.npy", mode="w+", dtype=np.float16, shape=(len(files), D))
    for i, datas in batches():
        t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); tick("backbone", t)
        b = p.shape[0]; y = Y[r0:r0 + b]; CO[r0:r0 + b] = c.half().cpu().numpy(); MO[r0:r0 + b] = p.mean(1).half().cpu().numpy(); r0 += b
        p = p.half().float()                                                    # same fp16 rounding as the stored patches of RUN 10
        t = time.time(); P = p.reshape(-1, D); ps = p.sum(1).double()
        st["nP"] += float(P.shape[0]); st["n"] += b; st["sp"] += ps.sum(0); st["spp"] += (P.T @ P).double(); st["cps"] += y.T @ ps; st["cn"] += y.sum(0); tick("stats_raw", t)
        for s, R in RS.items():
            t = time.time(); h = torch.relu(P @ R); hs = h.view(b, NPt, Dr).sum(1).double(); st[f"sh{s}"] += hs.sum(0); st[f"shh{s}"] += (h.T @ h).double(); st[f"cph{s}"] += y.T @ hs; del h; tick("stats_rp", t)
        STATS["images"] += b
        if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    assert r0 == len(Y); CO.flush(); MO.flush()
    np.savez(job["out"] + ".npz", **{k: (v.cpu().numpy() if torch.is_tensor(v) else np.array(v)) for k, v in st.items()})
    STATS["accumulator_bytes"] = int(sum((v.numel() * v.element_size()) for v in st.values() if torch.is_tensor(v)))
elif mode == "score":
    H = np.load(job["heads"]); PRE = list(job["pre"]); Wt = {k: torch.tensor(H[f"W_{k}"], dtype=torch.float32, device=dev) for k in PRE}
    PJ = {k: (torch.tensor(H[f"mu_{k}"], dtype=torch.float32, device=dev), torch.tensor(H[f"P_{k}"], dtype=torch.float32, device=dev)) for k in PRE if k.startswith("pca")}
    RPS = {k: rproj(*rpkey(k)) for k in PRE if k.startswith("rp")}; n = len(files); NC = int(job.get("n_classes", 80))
    APS = dict(job.get("aps") or {}); APS.update({"ap": job["ap"]} if job.get("ap") else {}); APM = {}   # several attentive probes may be scored in one pass
    for nm_, pth in APS.items(): APM[nm_] = AP(D, C=NC).to(dev).eval(); APM[nm_].load_state_dict(torch.load(pth, map_location=dev))
    out = {(k, kk): np.lib.format.open_memmap(f"{job['out']}_{k}_k{kk}.npy", mode="w+", dtype=np.float32, shape=(n, Wt[k].shape[1])) for k in PRE for kk in (1, 3)}
    O = {nm: np.lib.format.open_memmap(f"{job['out']}_{nm}.npy", mode="w+", dtype=np.float16, shape=(n, D)) for nm in ("cls", "mp")}
    for nm_ in APM: O[nm_] = np.lib.format.open_memmap(f"{job['out']}_{nm_}.npy", mode="w+", dtype=np.float32, shape=(n, NC))
    for i, datas in batches():
        t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); tick("backbone", t); b = len(p)
        O["cls"][i:i + b] = c.half().cpu().numpy(); O["mp"][i:i + b] = p.mean(1).half().cpu().numpy(); p = p.half().float()   # same fp16 rounding as the stored patches
        for k in PRE:
            t = time.time(); f = (p - PJ[k][0]) @ PJ[k][1] if k in PJ else p if k == "raw" else torch.relu(p @ RPS[k]); top = (f @ Wt[k]).topk(3, dim=1).values; del f
            out[(k, 1)][i:i + b] = top[:, 0].cpu().numpy(); out[(k, 3)][i:i + b] = top.mean(1).cpu().numpy(); tick(f"score_{k}", t)
        for nm_, M_ in APM.items():
            t = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"): O[nm_][i:i + b] = M_(c.half().float(), p).float().cpu().numpy()
            tick(f"score_{nm_}", t)
        STATS["images"] += b
        if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{n} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    for v in list(out.values()) + list(O.values()): v.flush()
STATS["seconds"] = round(time.time() - t0, 1); STATS["timing_s"] = {k: round(v, 1) for k, v in TIM.items()}
STATS["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0
json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
