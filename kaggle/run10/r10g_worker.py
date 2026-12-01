# Single-class gap, part 2, test-C worker: backbone (worker_nb1.py, unchanged) -> fp16-rounded patch tokens -> ReLU(p R_8192) @ W for the given heads;
# image score = top-1 and mean of top-3 patch scores (both written). No patch is saved.
import os, sys
_d = os.path.dirname(os.path.abspath(__file__)); _src = open(f"{_d}/worker_nb1.py").read(); exec(_src[:_src.index('mode = job["mode"]; t0')])
t0 = time.time(); n = len(files); Dr = int(job["D"]); g = torch.Generator(device=dev).manual_seed(0 * 100003 + Dr); R = torch.randn(D, Dr, generator=g, device=dev)
W = torch.tensor(np.load(job["W"]), dtype=torch.float32, device=dev); O1 = np.lib.format.open_memmap(f"{job['out']}_k1.npy", mode="w+", dtype=np.float32, shape=(n, W.shape[1]))
O3 = np.lib.format.open_memmap(f"{job['out']}_k3.npy", mode="w+", dtype=np.float32, shape=(n, W.shape[1])); OC = np.lib.format.open_memmap(f"{job['out']}_cls.npy", mode="w+", dtype=np.float16, shape=(n, D))
for i, datas in batches():
    outs = run_safe(lambda d: tokens(preprocess(decode(d))), datas); c = torch.cat([o[0] for o in outs]); p = torch.cat([o[1] for o in outs]).half().float(); b = len(p)
    top = (torch.relu(p @ R) @ W).topk(3, dim=1).values; O1[i:i + b] = top[:, 0].cpu().numpy(); O3[i:i + b] = top.mean(1).cpu().numpy(); OC[i:i + b] = c.half().cpu().numpy(); STATS["images"] += b
    if (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{n} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
for v in (O1, O3, OC): v.flush()
STATS["seconds"] = round(time.time() - t0, 1); json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
