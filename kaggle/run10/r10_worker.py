# RUN 10 GPU worker (one process per GPU). Model / decoding / 448x448 stretch / tokens() of worker_nb1.py, unchanged.
#  "save":  raw 768-d patch tokens (fp16), CLS (fp16) and mean patch (fp16) of the given images into rows [row0, row0 + n) of the parent's memmaps.
#  "score": test-C pass without saving patches: L heads (pca0 / raw / rp8192, every eps, top-k mean k in {1, 3}), attentive-probe logits, CLS and mean patch.
import os, sys
_d = os.path.dirname(os.path.abspath(__file__)); _src = open(f"{_d}/worker_nb1.py").read(); exec(_src[:_src.index('mode = job["mode"]; t0')]); exec(open(f"{_d}/r10_ap.py").read())
mode = job["mode"]; t0 = time.time(); TIM = {}
def tick(k, t):
    if dev.type == "cuda": torch.cuda.synchronize()
    TIM[k] = TIM.get(k, 0.0) + time.time() - t
if mode == "save":
    MP, MC, MM = (np.load(job[k], mmap_mode="r+") for k in ("mm_patch", "mm_cls", "mm_mp")); r0 = job["row0"]; bad = 0
    for i, datas in batches():
        t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); tick("backbone", t)
        t = time.time(); a = r0 + i; b = len(p); p16 = p.half(); bad += int((~torch.isfinite(p16)).sum())
        MP[a:a + b] = p16.cpu().numpy(); MC[a:a + b] = c.half().cpu().numpy(); MM[a:a + b] = p.mean(1).half().cpu().numpy(); tick("write", t); STATS["images"] += b
        if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    for m in (MP, MC, MM): m.flush()
    STATS["nonfinite_fp16"] = bad; assert bad == 0, "non-finite fp16 patches"
elif mode == "score":
    H = np.load(job["heads"]); PRE = list(job["pre"]); Wt = {k: torch.tensor(H[f"W_{k}"], dtype=torch.float32, device=dev) for k in PRE}
    PJ = {k: (torch.tensor(H[f"mu_{k}"], dtype=torch.float32, device=dev), torch.tensor(H[f"P_{k}"], dtype=torch.float32, device=dev)) for k in PRE if k.startswith("pca")}
    RPS = {}
    for k in PRE:
        if k.startswith("rp"): g = torch.Generator(device=dev).manual_seed(0 * 100003 + int(k[2:])); RPS[k] = torch.randn(D, int(k[2:]), generator=g, device=dev)
    APM = AP(D).to(dev).eval(); APM.load_state_dict(torch.load(job["ap"], map_location=dev)); n = len(files)
    out = {(k, kk): np.lib.format.open_memmap(f"{job['out']}_{k}_k{kk}.npy", mode="w+", dtype=np.float32, shape=(n, Wt[k].shape[1])) for k in PRE for kk in (1, 3)}
    O = {nm: np.lib.format.open_memmap(f"{job['out']}_{nm}.npy", mode="w+", dtype=np.float32 if nm == "ap" else np.float16, shape=(n, 80 if nm == "ap" else D)) for nm in ("ap", "cls", "mp")}
    for i, datas in batches():
        t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); tick("backbone", t); b = len(p)
        O["cls"][i:i + b] = c.half().cpu().numpy(); O["mp"][i:i + b] = p.mean(1).half().cpu().numpy(); p = p.half().float()   # same fp16 rounding as the saved learning patches
        for k in PRE:
            t = time.time(); f = (p - PJ[k][0]) @ PJ[k][1] if k in PJ else p if k == "raw" else torch.relu(p @ RPS[k]); top = (f @ Wt[k]).topk(3, dim=1).values; del f
            out[(k, 1)][i:i + b] = top[:, 0].cpu().numpy(); out[(k, 3)][i:i + b] = top.mean(1).cpu().numpy(); tick(f"score_{k}", t)
        t = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"): O["ap"][i:i + b] = APM(c.half().float(), p).float().cpu().numpy()
        tick("score_ap", t); STATS["images"] += b
        if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{n} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    for v in list(out.values()) + list(O.values()): v.flush()
STATS["seconds"] = round(time.time() - t0, 1); STATS["timing_s"] = {k: round(v, 1) for k, v in TIM.items()}
STATS["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0
json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
