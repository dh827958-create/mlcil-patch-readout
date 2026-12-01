# RUN 11 test-C worker: backbone (worker_nb1.py, unchanged) -> fp16-rounded CLS / patch tokens -> logits of the given attentive probes. No patch is saved.
import os, sys
_d = os.path.dirname(os.path.abspath(__file__)); _src = open(f"{_d}/worker_nb1.py").read(); exec(_src[:_src.index('mode = job["mode"]; t0')]); exec(open(f"{_d}/r11_ap.py").read())
t0 = time.time(); TIM = {}; n = len(files); M = {}
for nm, (cfg, path) in job["models"].items():
    m = APx(D, **cfg).to(dev).eval(); m.load_state_dict(torch.load(path, map_location=dev)); M[nm] = m
O = {nm: np.lib.format.open_memmap(f"{job['out']}_{nm}.npy", mode="w+", dtype=np.float32, shape=(n, 80)) for nm in M}; OC = np.lib.format.open_memmap(f"{job['out']}_cls.npy", mode="w+", dtype=np.float16, shape=(n, D))
for i, datas in batches():
    t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]).half().float(); b = len(p)
    if dev.type == "cuda": torch.cuda.synchronize()
    TIM["backbone"] = TIM.get("backbone", 0) + time.time() - t; OC[i:i + b] = c.half().cpu().numpy()
    for nm, m in M.items():
        t = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"): O[nm][i:i + b] = m(c.half().float(), p).float().cpu().numpy()
        TIM[f"score_{nm}"] = TIM.get(f"score_{nm}", 0) + time.time() - t
    STATS["images"] += b
    if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{n} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
for v in list(O.values()) + [OC]: v.flush()
STATS["seconds"] = round(time.time() - t0, 1); STATS["timing_s"] = {k: round(v, 1) for k, v in TIM.items()}
STATS["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0
json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
