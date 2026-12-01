# RUN 12 test-C worker: backbone (worker_nb1.py, unchanged) -> fp16-rounded tokens -> (a) ReLU(p R_8192) @ W for every closed-form snapshot (top-k mean,
# k of the joint selection), (b) logits of every sequential attentive-probe snapshot, (c) CLS and mean patch. No patch is saved.
import os, sys
_d = os.path.dirname(os.path.abspath(__file__)); _src = open(f"{_d}/worker_nb1.py").read(); exec(_src[:_src.index('mode = job["mode"]; t0')]); exec(open(f"{_d}/r10_ap.py").read())
t0 = time.time(); TIM = {}; n = len(files); K = int(job["k"]); Dr = int(job["D"])
g = torch.Generator(device=dev).manual_seed(0 * 100003 + Dr); R = torch.randn(D, Dr, generator=g, device=dev); W = torch.tensor(np.load(job["W"]), dtype=torch.float32, device=dev)
M = {}
for nm, path in job["models"].items(): m = AP(D).to(dev).eval(); m.load_state_dict(torch.load(path, map_location=dev)); M[nm] = m
OL = np.lib.format.open_memmap(f"{job['out']}_L.npy", mode="w+", dtype=np.float32, shape=(n, W.shape[1])); OA = np.lib.format.open_memmap(f"{job['out']}_AP.npy", mode="w+", dtype=np.float32, shape=(len(M), n, 80))
OC = np.lib.format.open_memmap(f"{job['out']}_cls.npy", mode="w+", dtype=np.float16, shape=(n, D)); OM = np.lib.format.open_memmap(f"{job['out']}_mp.npy", mode="w+", dtype=np.float16, shape=(n, D))
def tk(k, t):
    if dev.type == "cuda": torch.cuda.synchronize()
    TIM[k] = TIM.get(k, 0) + time.time() - t
for i, datas in batches():
    t = time.time(); outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]); tk("backbone", t); b = len(p)
    OC[i:i + b] = c.half().cpu().numpy(); OM[i:i + b] = p.mean(1).half().cpu().numpy(); p = p.half().float(); c = c.half().float()
    t = time.time(); OL[i:i + b] = (torch.relu(p @ R) @ W).topk(K, dim=1).values.mean(1).cpu().numpy(); tk("score_L", t)
    t = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        for j, m in enumerate(M.values()): OA[j, i:i + b] = m(c, p).float().cpu().numpy()
    tk("score_AP", t); STATS["images"] += b
    if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{n} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
for v in (OL, OA, OC, OM): v.flush()
STATS["seconds"] = round(time.time() - t0, 1); STATS["timing_s"] = {k: round(v, 1) for k, v in TIM.items()}; STATS["model_order"] = list(M)
STATS["gpu_max_alloc_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0
json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
