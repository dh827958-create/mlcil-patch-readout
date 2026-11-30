# GPU worker: one process per GPU (CUDA_VISIBLE_DEVICES set by the parent). usage: python worker_nb1.py job.json
import sys, json, time, threading, queue, numpy as np, torch, timm
import torch.nn.functional as F
from torchvision.io import decode_jpeg, decode_image, read_file, ImageReadMode
from PIL import Image

job = json.load(open(sys.argv[1]))
dev = torch.device("cuda" if torch.cuda.is_available() and not job["dryrun"] else "cpu")
HALF = dev.type == "cuda" and not job.get("fp32", False)   # frozen backbone in fp16 on GPU (fp32 where fp16 overflows); stats fp32/fp64
S = job["img_size"]
files = json.load(open(job["files"]))
log = lambda *a: print(f"[{job['tag']}]", *a, flush=True)

def make_model(fp32=False):
    name = job["model"]
    if name.startswith("ibot:"):                      # official iBOT teacher weights into the timm ViT (all keys must match)
        import os, urllib.request
        from timm.models.vision_transformer import checkpoint_filter_fn
        m = timm.create_model(name[5:], pretrained=False, num_classes=0, **job["kw"])
        if not job["dryrun"]:
            ck = "/kaggle/working/_ibot_teacher.pth"
            if not os.path.exists(ck): urllib.request.urlretrieve(job["ibot_url"], ck)
            sd = torch.load(ck, map_location="cpu"); sd = sd.get("state_dict", sd)
            sd = {k.replace("backbone.", "").replace("module.", ""): v for k, v in sd.items() if not k.startswith("head")}
            r = m.load_state_dict(checkpoint_filter_fn(sd, m), strict=False); assert not r.missing_keys and not r.unexpected_keys, r
        m.pretrained_cfg = dict(m.pretrained_cfg, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))   # iBOT uses ImageNet normalisation
        m = m.eval().to(dev)
    else:
        m = timm.create_model(name, pretrained=not job["dryrun"], num_classes=0, **job["kw"]).eval().to(dev)
    return m if (fp32 or not HALF) else m.half()

model = make_model()
cfg = model.pretrained_cfg
MEAN = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); STD = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
PREFIX = model.num_prefix_tokens     # 1 CLS (+4 registers for DINOv2-reg). Registers are dropped (decision 10).
D = model.num_features
STATS = {"decode_fallback": 0, "oom_halvings": 0, "images": 0}

def decode(datas):
    out = []
    if dev.type == "cuda":
        try:
            return decode_jpeg(datas, mode=ImageReadMode.RGB, device=dev)   # nvjpeg: CPU (4 vCPU) is the bottleneck otherwise
        except Exception:
            pass
    for d in datas:  # per-image path (CMYK / odd JPEGs that nvjpeg rejects); counted in stats
        try:
            if dev.type != "cuda": raise RuntimeError
            out.append(decode_jpeg(d, mode=ImageReadMode.RGB, device=dev))
        except Exception:
            if dev.type == "cuda": STATS["decode_fallback"] += 1
            out.append(decode_image(d, mode=ImageReadMode.RGB).to(dev))
    return out

def preprocess(imgs):
    # Stretch to SxS (no crop, decision 3), bicubic + antialias, then the backbone's own mean/std.
    xs = [F.interpolate(im[None].float(), size=(S, S), mode="bicubic", antialias=True, align_corners=False) for im in imgs]
    x = (torch.cat(xs).clamp_(0, 255) / 255 - MEAN) / STD
    return x.half() if HALF else x

@torch.no_grad()
def tokens(x, m=None):
    m = m or model; tr = m.forward_features(x); t = tr.float()   # timm applies the final norm here
    if not torch.isfinite(t).all(): raise FloatingPointError(f"non-finite backbone output ({(~torch.isfinite(t)).sum().item()} values)")
    assert t.shape[1] == PREFIX + (S // model.patch_embed.patch_size[0]) ** 2, t.shape
    g = t[:, 0] if PREFIX > 0 else m.forward_head(tr, pre_logits=True).float()   # no CLS (SigLIP 2): attention-pool output
    return g, t[:, PREFIX:]                                # global (CLS), patch tokens (registers removed)

def batches():
    q = queue.Queue(maxsize=3); B = job["batch"]
    def reader():
        for i in range(0, len(files), B): q.put((i, [read_file(f) for f in files[i:i + B]]))
        q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    while (it := q.get()) is not None: yield it

def run_safe(fn, imgs):
    # OOM: halve the sub-batch until 1 (recorded)
    b = len(imgs); outs = []; i = 0
    while i < len(imgs):
        try:
            outs.append(fn(imgs[i:i + b])); i += b
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); assert b > 1, "OOM at batch 1"; b //= 2; STATS["oom_halvings"] += 1
    return outs

mode = job["mode"]; t0 = time.time()
if mode == "check":
    # mandatory self-check: (a) GPU decode+resize vs PIL pipeline, (b) fp16 vs fp32 model, (c) token count
    m32 = make_model(fp32=True); m32.load_state_dict({k: v.float() for k, v in model.state_dict().items()})  # same weights
    datas = [read_file(f) for f in files]
    x = preprocess(decode(datas))
    c16, _ = tokens(x); c32a, _ = tokens(x.float(), m32)
    pil = []
    for f in files:
        im = Image.open(f).convert("RGB").resize((S, S), Image.BICUBIC)
        pil.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
    xp = ((torch.stack(pil).to(dev).float() / 255 - MEAN) / STD)
    c32b, _ = tokens(xp, m32)
    cos = lambda a, b: F.cosine_similarity(a, b, dim=1)
    res = {"fp16_vs_fp32_cls_cos_min": cos(c16, c32a).min().item(),
           "gpu_vs_pil_preproc_cls_cos_min": cos(c32a, c32b).min().item(),
           "prefix_tokens": PREFIX, "dim": D, "n_patches": (S // model.patch_embed.patch_size[0]) ** 2,
           "mean": list(cfg["mean"]), "std": list(cfg["std"]), "device": str(dev)}
    json.dump(res, open(job["out"], "w")); log(res)
elif mode == "pcafit":
    s = torch.zeros(D, dtype=torch.float64, device=dev); xtx = torch.zeros(D, D, dtype=torch.float64, device=dev); n = 0
    for i, datas in batches():
        def f(d):
            _, p = tokens(preprocess(decode(d))); return p.reshape(-1, D)
        for p in run_safe(f, datas):
            s += p.sum(0).double(); xtx += (p.T @ p).double(); n += p.shape[0]
        STATS["images"] += len(datas)
    np.savez(job["out"], s=s.cpu().numpy(), xtx=xtx.cpu().numpy(), n=n)
    log("pcafit patches", n)
elif mode == "part":
    # full-COCO part: one pass over this part's images. Writes CLS / mean patch (fp16) of every image, PCA patches (fp16) of the
    # images flagged keep, per-image patch sums (train), and UNNORMALISED block statistics of the train images on PCA patches:
    # n, sum f, sum f f^T (f = [CLS, mean patch]), sum y, sum f y^T (all 80 labels), n patches, sum p, sum p p^T, class patch sums.
    import os
    P = np.load(job["pca"]); mu = torch.tensor(P["mu"], device=dev).float(); W = torch.tensor(P["W"], device=dev).float(); DP = W.shape[1]
    SP = job["split_of"]; KEEP = np.load(job["keep"]); OUTD = job["outdir"]; os.makedirs(OUTD, exist_ok=True)
    BM = torch.tensor(np.load(job["blocks"]), device=dev)            # (n_train_files x n_blocks) bool, train rows in file order
    YT = torch.tensor(np.load(job["labels"]), dtype=torch.float64, device=dev)   # (n_train_files x C)
    NB = BM.shape[1]; C = YT.shape[1]; DF = 2 * D; NPt = (S // model.patch_embed.patch_size[0]) ** 2
    st = {"n": torch.zeros(NB, dtype=torch.float64, device=dev), "sf": torch.zeros(NB, DF, dtype=torch.float64, device=dev),
          "sff": torch.zeros(NB, DF, DF, dtype=torch.float64, device=dev), "sy": torch.zeros(NB, C, dtype=torch.float64, device=dev),
          "sfy": torch.zeros(NB, DF, C, dtype=torch.float64, device=dev), "sp": torch.zeros(NB, DP, dtype=torch.float64, device=dev),
          "spp": torch.zeros(NB, DP, DP, dtype=torch.float64, device=dev), "cps": torch.zeros(NB, C, DP, dtype=torch.float64, device=dev),
          "cn": torch.zeros(NB, C, dtype=torch.float64, device=dev)}
    cnt = {sp_: int((np.array(SP) == sp_).sum()) for sp_ in set(SP)}; row_in = {sp_: 0 for sp_ in cnt}; tr_row = 0
    keep_cnt = {sp_: int(sum(1 for i, x in enumerate(SP) if x == sp_ and KEEP[i])) for sp_ in cnt}
    mm = {}
    for sp_, n_ in cnt.items():
        mm[f"cls_{sp_}"] = np.lib.format.open_memmap(f"{OUTD}/cls_{sp_}.npy", mode="w+", dtype=np.float16, shape=(n_, D))
        mm[f"mp_{sp_}"] = np.lib.format.open_memmap(f"{OUTD}/mp_{sp_}.npy", mode="w+", dtype=np.float16, shape=(n_, D))
        if keep_cnt[sp_]: mm[f"patch_{sp_}"] = np.lib.format.open_memmap(f"{OUTD}/patch_{sp_}.npy", mode="w+", dtype=np.float16, shape=(keep_cnt[sp_], NPt, DP))
    if "train" in cnt: mm["ps_train"] = np.lib.format.open_memmap(f"{OUTD}/ps_train.npy", mode="w+", dtype=np.float64, shape=(cnt["train"], DP))
    kept_row = {sp_: 0 for sp_ in cnt}; nonfinite = 0; overflow = 0; t_rate = None
    for i, datas in batches():
        def f(d):
            c, p = tokens(preprocess(decode(d))); z = (p - mu) @ W
            return c, p.mean(1), z
        outs = run_safe(f, datas)
        c = torch.cat([o[0] for o in outs]); mp_ = torch.cat([o[1] for o in outs]); z = torch.cat([o[2] for o in outs])
        overflow += int((z.abs() > 65000).sum()) + int((c.abs() > 65000).sum()) + int((mp_.abs() > 65000).sum())
        c16, mp16, z16 = c.half(), mp_.half(), z.half()
        nonfinite += int((~torch.isfinite(z16)).sum()) + int((~torch.isfinite(c16)).sum()) + int((~torch.isfinite(mp16)).sum())
        sps = SP[i:i + len(datas)]; kp = KEEP[i:i + len(datas)]
        for j, sp_ in enumerate(sps):
            r = row_in[sp_]; mm[f"cls_{sp_}"][r] = c16[j].cpu().numpy(); mm[f"mp_{sp_}"][r] = mp16[j].cpu().numpy(); row_in[sp_] += 1
            if kp[j]: mm[f"patch_{sp_}"][kept_row[sp_]] = z16[j].cpu().numpy(); kept_row[sp_] += 1
        tr = [j for j, sp_ in enumerate(sps) if sp_ == "train"]
        if tr:
            tj = torch.tensor(tr, device=dev); zf = z16[tj].float(); ps = zf.sum(1).double()                 # per-image patch sums (as NB4 / NB6)
            fe = torch.cat([c16[tj], mp16[tj]], 1).double(); rows = torch.arange(tr_row, tr_row + len(tr), device=dev)
            mm["ps_train"][tr_row:tr_row + len(tr)] = ps.cpu().numpy(); y = YT[rows]; bm = BM[rows]
            for b in torch.nonzero(bm.any(0)).flatten().tolist():
                s_ = bm[:, b]; fb, yb, pb = fe[s_], y[s_], ps[s_]; xb = zf[s_].reshape(-1, DP)
                st["n"][b] += len(fb); st["sf"][b] += fb.sum(0); st["sff"][b] += fb.T @ fb; st["sy"][b] += yb.sum(0); st["sfy"][b] += fb.T @ yb
                st["sp"][b] += pb.sum(0); st["spp"][b] += (xb.T @ xb).double(); st["cps"][b] += yb.T @ pb; st["cn"][b] += yb.sum(0)
            tr_row += len(tr)
        STATS["images"] += len(datas)
        el = time.time() - t0
        if t_rate is None and el > 120:
            t_rate = STATS["images"] / el; log(f"after {el:.0f}s: {t_rate:.1f} img/s, ETA {(len(files) - STATS['images']) / t_rate / 60:.1f} min")
        elif (i // job["batch"]) % 50 == 0: log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / el:.1f} img/s")
    for v in mm.values(): v.flush()
    assert all(row_in[k] == cnt[k] for k in cnt) and all(kept_row[k] == keep_cnt[k] for k in cnt) and tr_row == cnt.get("train", 0)
    iu = np.triu_indices(DF); out = {}
    for b, name in enumerate(job["block_names"]):
        o = {k: v[b].cpu().numpy() for k, v in st.items()}; o["sff"] = o["sff"][iu]; o["nP"] = o["n"] * NPt
        for k, v in o.items(): out[f"{name}|{k}"] = v
    np.savez(f"{OUTD}/blocks.npz", **out)
    STATS.update({"nonfinite_fp16": nonfinite, "abs_over_65000": overflow, "counts": cnt, "kept": keep_cnt, "n_patches_per_image": NPt, "pca_dim": DP})
    assert nonfinite == 0, f"non-finite values after the fp16 cast: {nonfinite}"
else:  # extract
    P = np.load(job["pca"]); mu = torch.tensor(P["mu"], device=dev).float(); W = torch.tensor(P["W"], device=dev).float()
    r0 = job["row0"]
    mm = {k: np.load(f, mmap_mode="r+") for k, f in job["mm"].items()}       # "patch" optional; "lscore" optional
    if job.get("lheads"):   # frozen local heads (NB5): image score = mean top-k of (z[:d] @ W + b), one per seed
        LH = np.load(job["lheads"]); LW = torch.tensor(LH["W"], device=dev).float(); LB = torch.tensor(LH["b"], device=dev).float()
        LK = [int(k) for k in LH["k"]]; LD = [int(d) for d in LH["d"]]
    for i, datas in batches():
        def f(d):
            c, p = tokens(preprocess(decode(d)))
            z = (p - mu) @ W                                # PCA projection of patch tokens
            ls = None
            if job.get("lheads"):
                ls = torch.stack([(z[:, :, :LD[i]] @ LW[i] + LB[i]).topk(LK[i], dim=1).values.mean(1) for i in range(len(LK))]).cpu().numpy()
            return c.half().cpu().numpy(), p.mean(1).half().cpu().numpy(), (z.half().cpu().numpy() if "patch" in mm else None), ls
        outs = run_safe(f, datas); a = r0 + i
        c = np.concatenate([o[0] for o in outs]); mp = np.concatenate([o[1] for o in outs])
        mm["cls"][a:a + len(c)] = c; mm["meanpatch"][a:a + len(c)] = mp
        if "patch" in mm: mm["patch"][a:a + len(c)] = np.concatenate([o[2] for o in outs])
        if "lscore" in mm: mm["lscore"][:, a:a + len(c)] = np.concatenate([o[3] for o in outs], axis=1)
        STATS["images"] += len(datas)
        if (i // job["batch"]) % 20 == 0:
            log(f"{STATS['images']}/{len(files)} imgs, {STATS['images'] / (time.time() - t0):.1f} img/s")
    for v in mm.values(): v.flush()
STATS["seconds"] = round(time.time() - t0, 1)
json.dump(STATS, open(job["out"] + ".stats.json", "w")); log("done", STATS)
