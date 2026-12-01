# RUN 17: attentive probe (RUN 10 architecture, 7,151,696 parameters) on COCO 72k, trained ONLINE: every step runs the frozen backbone (no_grad) on the
# batch images (half of the batch on each GPU) and feeds the tokens to the probe; nothing is stored. Fit on the 57,665 non-holdout learning images,
# holdout mAP after every epoch, no refit. BCE, AdamW (weight decay 0.01), batch 128, 6 epochs, 1 warm-up epoch then cosine to 0, shuffle per epoch with
# RandomState(0) (RUN 10), fp16 autocast + GradScaler (RUN 10). Tokens rounded to fp16 exactly as the stored RUN 10 tokens (p.half().float()).
#  KIND "pilot": (a) online tokens of the first 100 images of the stored 9k level vs the stored RUN 10 patches (min cosine); (b) time of one epoch on
#               2,000 fitting images (backbone and probe apart) + holdout eval on 500, extrapolated to the full run.
#  KIND "train": one lr per notebook; checkpoint after every epoch (resume from a previous version's state if given as input); then the test-C logits of
#               the epoch with the best holdout mAP. Outputs: ap72k_<bk>_lr<lr>.npz (holdout logits of every epoch, test-C logits of the best epoch).
import os, sys, json, time, glob, traceback, hashlib, base64, io, math, threading, queue, resource, gc
import numpy as np, torch, torch.nn.functional as Fn
DRYRUN = os.environ.get("NB2_DRYRUN") == "1"; WORK = os.environ.get("NB2_WORK", "/kaggle/working"); INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); os.chdir(WORK); sys.path.insert(0, WORK)
if not DRYRUN: import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
import timm
from torchvision.io import decode_jpeg, decode_image, read_file, ImageReadMode
from lib_nb2 import mAP
RES = {"run": 17, "decoder": "nvjpeg in a per-pass child process", "kind": KIND, "backbone": BACKBONE, "lr": LR, "commit": COMMIT, "checks": {}, "timings": {}, "failed": [], "notes": []}; FAILED = RES["failed"]; T0 = time.time()
TAG = f"{BACKBONE}_lr{LR:g}" if KIND == "train" else f"{BACKBONE}_pilot"
def save17(): json.dump(RES, open(f"{WORK}/results_run17_{TAG}.json", "w"), indent=1, default=float)
save_res = save17
class guard:
    def __init__(self, n): self.n = n
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.n}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.n] = round(time.time() - self.t, 1)
        if et is not None: traceback.print_exception(et, e, tb); FAILED.append(self.n)
        save17(); return et is not None and et is not KeyboardInterrupt
MODE = "full"; exec(open(f"{WORK}/f0_common.py").read()); exec(open(f"{WORK}/r10_ap.py").read())
C = 80; HOLD = BLK["one|hold"]; Fi = np.where(~HOLD)[0]; Hi = np.where(HOLD)[0]; Yh = Ytr[Hi].astype(np.uint8)
RES["n"] = {"fit": int(len(Fi)), "hold": int(len(Hi)), "testc": int(len(TC))}; print(RES["n"], flush=True)
cuda = torch.cuda.is_available() and not DRYRUN; DEVS = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] if cuda else [torch.device("cpu")] * 2; dv = DEVS[0]
NAME, KW = MODEL, {"img_size": IMG_SIZE}
if DRYRUN: NAME, KW = ("vit_small_patch14_reg4_dinov2", {"img_size": IMG_SIZE}) if PATCH == 14 else ("vit_tiny_patch16_224", {"img_size": IMG_SIZE})
# ---------- backbone replicas: model / decoding / 448x448 stretch / tokens() of worker_nb1.py (copied; checked against the stored RUN 10 patches) ----------
class BB:
    def __init__(s, dev):
        s.dev = dev; s.half = dev.type == "cuda" and not FP32; m = timm.create_model(NAME, pretrained=not DRYRUN, num_classes=0, **KW).eval().to(dev); s.m = m.half() if s.half else m
        cfg = s.m.pretrained_cfg; s.mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1); s.std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1); s.pre = s.m.num_prefix_tokens
        s.fallback = 0; s.oom = 0; s.t = 0.0
    def decode(s, datas):
        if s.dev.type == "cuda":
            try: return decode_jpeg(datas, mode=ImageReadMode.RGB, device=s.dev)
            except Exception: pass
        out = []
        for d in datas:
            try:
                if s.dev.type != "cuda": raise RuntimeError
                out.append(decode_jpeg(d, mode=ImageReadMode.RGB, device=s.dev))
            except Exception:
                if s.dev.type == "cuda": s.fallback += 1
                out.append(decode_image(d, mode=ImageReadMode.RGB).to(s.dev))
        return out
    def preprocess(s, imgs):
        xs = [Fn.interpolate(im[None].float(), size=(IMG_SIZE, IMG_SIZE), mode="bicubic", antialias=True, align_corners=False) for im in imgs]
        x = (torch.cat(xs).clamp_(0, 255) / 255 - s.mean) / s.std; return x.half() if s.half else x
    def tokens(s, x):
        t = s.m.forward_features(x).float()
        if not torch.isfinite(t).all(): raise FloatingPointError("non-finite backbone output")
        return t[:, 0], t[:, s.pre:]
    @torch.no_grad()
    def run_x(s, x):
        """CLS and patch tokens (fp16, as stored by RUN 10) of a preprocessed batch (from the decoder process); OOM: halve the sub-batch."""
        t0 = time.time(); x = x.to(s.dev); b = min(len(x), 32); cs, ps = [], []; i = 0
        while i < len(x):
            try: c, p = s.tokens(x[i:i + b]); cs.append(c.half()); ps.append(p.half()); i += b
            except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); assert b > 1, "OOM at batch 1"; b //= 2; s.oom += 1
        if s.dev.type == "cuda": torch.cuda.synchronize(s.dev)
        s.t += time.time() - t0; return torch.cat(cs), torch.cat(ps)
    @torch.no_grad()
    def run(s, datas):
        """CLS (fp16) and patch tokens (fp16, as stored by RUN 10) of the given encoded images; OOM: halve the sub-batch."""
        t0 = time.time(); b = min(len(datas), 32); cs, ps = [], []; i = 0
        while i < len(datas):
            try: c, p = s.tokens(s.preprocess(s.decode(datas[i:i + b]))); cs.append(c.half()); ps.append(p.half()); i += b
            except torch.cuda.OutOfMemoryError: torch.cuda.empty_cache(); assert b > 1, "OOM at batch 1"; b //= 2; s.oom += 1
        if s.dev.type == "cuda": torch.cuda.synchronize(s.dev)
        s.t += time.time() - t0; return torch.cat(cs), torch.cat(ps)
BBS = [BB(d) for d in DEVS[:2]]; DM = BBS[0].m.num_features; NPI = (IMG_SIZE // PATCH) ** 2; RES["embed_dim"] = DM
import multiprocessing as mp
sys.path.insert(0, WORK); import r17_dec
CTX = mp.get_context("spawn")
def tokens_stream(files, bs):
    """yields (cls, patches) on dv for consecutive batches of `bs` files; the two halves of each batch are decoded by one short-lived decoder process per GPU
    (restarted for every pass) and run through the backbone on the two GPUs in parallel."""
    batches = [files[i:i + bs] for i in range(0, len(files), bs)]; halves = [[b[:(len(b) + 1) // 2], b[(len(b) + 1) // 2:]] for b in batches]; P, RQ, RS = [], [], []
    for k, bb in enumerate(BBS):
        rq, rs = CTX.Queue(maxsize=4), CTX.Queue(maxsize=4); g = bb.dev.index if bb.dev.type == "cuda" else None
        pr = CTX.Process(target=r17_dec.loop, args=(g, bb.half, [float(x) for x in bb.m.pretrained_cfg["mean"]], [float(x) for x in bb.m.pretrained_cfg["std"]], IMG_SIZE, rq, rs), daemon=True); pr.start(); P.append(pr); RQ.append(rq); RS.append(rs)
    def feeder():
        for i, hv in enumerate(halves):
            for k in range(2):
                if hv[k]: RQ[k].put((i, hv[k]))
        for k in range(2): RQ[k].put(None)
    threading.Thread(target=feeder, daemon=True).start()
    try:
        for i, hv in enumerate(halves):
            out = [None, None]
            def work(k):
                if not hv[k]: return
                j, x, fb = RS[k].get(timeout=900); assert j == i; BBS[k].fallback += fb; out[k] = BBS[k].run_x(torch.from_numpy(x))
            th = [threading.Thread(target=work, args=(k,)) for k in range(2)]; [x.start() for x in th]; [x.join() for x in th]
            res = [o for o in out if o is not None]; assert len(res) == sum(1 for h in hv if h), "decoder / backbone failure"
            yield torch.cat([r[0].to(dv) for r in res]), torch.cat([r[1].to(dv) for r in res])
    finally:
        for pr in P: pr.join(timeout=60) if pr.is_alive() else None
        for pr in P:
            if pr.is_alive(): pr.terminate()
FN = lambda rows: [fname("train2014", TR[r]) for r in rows]
def logits(model, files, bs=128):
    model.eval(); outs = []
    for c, p in tokens_stream(files, bs):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda): outs.append(model(c.float(), p.float()).float().cpu().numpy())
    return np.concatenate(outs).astype(np.float64)
EP, WU, BSZ = (6, 1, 128) if not DRYRUN else (2, 1, 8)
def make_probe(lr, nsteps_epoch):
    torch.manual_seed(0); m = AP(DM).to(dv); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01); T, Wu = EP * nsteps_epoch, WU * nsteps_epoch
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, T=T, Wu=Wu: (s + 1) / Wu if s < Wu else 0.5 * (1 + math.cos(math.pi * (s - Wu) / max(1, T - Wu))))
    return m, opt, sch, torch.amp.GradScaler("cuda", enabled=cuda)
lossf = torch.nn.BCEWithLogitsLoss()
def train_steps(m, opt, sch, sc, rows, stats):
    m.train(); Yt = torch.tensor(Ytr[rows].astype(np.float32)); j = 0
    for c, p in tokens_stream(FN(rows), BSZ):
        t = time.time(); y = Yt[j:j + len(c)].to(dv); j += len(c); opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda): out = m(c.float(), p.float())
        sc.scale(lossf(out.float(), y)).backward(); sc.step(opt); sc.update(); sch.step()
        if cuda: torch.cuda.synchronize(dv)
        stats["probe"] += time.time() - t; stats["steps"] += 1
        if stats["steps"] % 50 == 0: print(f"  step {stats['steps']}  {j}/{len(rows)}  {time.time() - stats['t0']:.0f}s", flush=True)
    assert j == len(rows)
if KIND == "pilot":
    with guard("token_check"):   # first 100 images of the stored 9k level of RUN 10
        d = os.path.dirname(sorted(glob.glob(f"{INPUT}/**/patch_a.npy", recursive=True))[0]); ids = np.load(f"{d}/ids_a.npy")[:100]; P0 = np.load(f"{d}/patch_a.npy", mmap_mode="r")[:100].astype(np.float32)
        C0 = np.load(f"{d}/cls_a.npy")[:100].astype(np.float32); cs, ps = [], []
        for c, p in tokens_stream([fname("train2014", i) for i in ids], 50): cs.append(c.float().cpu().numpy()); ps.append(p.float().cpu().numpy())
        P1, C1 = np.concatenate(ps), np.concatenate(cs); cos = lambda a, b: (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
        RES["checks"]["token_cos_min"] = float(cos(P1, P0).min()); RES["checks"]["cls_cos_min"] = float(cos(C1, C0).min()); RES["checks"]["token_maxabs"] = float(np.abs(P1 - P0).max())
        RES["checks"]["token_check_pass"] = bool(RES["checks"]["token_cos_min"] >= 0.9999); print("token check", RES["checks"], flush=True)
    with guard("timing"):
        rows = Fi[np.random.RandomState(0).permutation(len(Fi))[:2000 if not DRYRUN else 24]]; m, opt, sch, sc = make_probe(3e-4, math.ceil(len(Fi) / BSZ))
        for b in BBS: b.t = 0.0
        st = {"probe": 0.0, "steps": 0, "t0": time.time()}; t = time.time(); train_steps(m, opt, sch, sc, rows, st); tr = time.time() - t; bb = max(b.t for b in BBS)
        hr = Hi[:500 if not DRYRUN else 12]; t = time.time(); _ = logits(m, FN(hr)); ev = time.time() - t
        per_img_tr, per_img_ev = tr / len(rows), ev / len(hr); ep_s = per_img_tr * len(Fi) + per_img_ev * len(Hi); tot = EP * ep_s + per_img_ev * len(TC)
        RES["timing_pilot"] = {"train_images": len(rows), "train_s": tr, "backbone_s_max_gpu": bb, "probe_s": st["probe"], "eval_images": len(hr), "eval_s": ev,
                               "epoch_est_s": ep_s, "total_est_h_per_lr": tot / 3600, "fits_12h_session": bool(tot / 3600 < 11.5)}
        print("timing", RES["timing_pilot"], flush=True)
else:
    OUT = f"{WORK}/ap72k_{TAG}.npz"; nst = math.ceil(len(Fi) / BSZ); m, opt, sch, sc = make_probe(LR, nst); gen = np.random.RandomState(0)
    H_LOG, CURVE, start = {}, {}, 1; prev = sorted(glob.glob(f"{INPUT}/**/ap72k_state_{TAG}.pt", recursive=True))
    if prev:   # resume from the state of a previous (cut) session
        S_ = torch.load(prev[0], map_location=dv); m.load_state_dict(S_["model"]); opt.load_state_dict(S_["opt"]); sch.load_state_dict(S_["sch"]); sc.load_state_dict(S_["scaler"])
        start = S_["epoch"] + 1; CURVE = {int(k): v for k, v in S_["curve"].items()}; z = np.load(prev[0].replace(f"ap72k_state_{TAG}.pt", f"ap72k_{TAG}.npz"))
        H_LOG = {int(k[5:]): z[k] for k in z.files if k.startswith("hold_") and k[5:].isdigit()}; RES["notes"].append(f"resumed after epoch {S_['epoch']}")
        for f in glob.glob(f"{os.path.dirname(prev[0])}/ap72k_model_{TAG}_ep*.pt"): os.system(f"cp {f} {WORK}/")
    RES["epochs"] = {}
    for ep in range(1, EP + 1):
        perm = gen.permutation(Fi)
        if ep < start: continue
        with guard(f"epoch{ep}"):
            for b in BBS: b.t = 0.0
            st = {"probe": 0.0, "steps": 0, "t0": time.time()}; t = time.time(); train_steps(m, opt, sch, sc, perm, st); tr = time.time() - t; bbt = [b.t for b in BBS]
            t = time.time(); hz = logits(m, FN(Hi)); ev = time.time() - t; CURVE[ep] = mAP(hz, Yh); H_LOG[ep] = hz.astype(np.float32)
            RES["epochs"][ep] = {"hold_mAP": CURVE[ep], "train_s": tr, "backbone_s_per_gpu": bbt, "probe_s": st["probe"], "holdout_eval_s": ev, "lr_end": sch.get_last_lr()[0]}
            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, f"{WORK}/ap72k_model_{TAG}_ep{ep}.pt")
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "scaler": sc.state_dict(), "epoch": ep, "curve": CURVE}, f"{WORK}/ap72k_state_{TAG}.pt")
            np.savez(OUT, **{f"hold_{e}": v for e, v in H_LOG.items()}, hold_ids=TR[Hi]); RES["curve"] = CURVE; print(f"[AP72k] epoch {ep}: hold mAP {CURVE[ep]:.2f}  train {tr:.0f}s eval {ev:.0f}s", flush=True)
        if FAILED: break
        el = time.time() - T0; per = tr + ev
        if ep < EP and el + per * 1.15 + ev * 0.8 > 11.6 * 3600: RES["notes"].append(f"stopped after epoch {ep} to stay inside the 12 h session; resume from ap72k_state"); RES["status"] = "PAUSED"; break
    if not FAILED and RES.get("status") != "PAUSED":
        with guard("testc"):
            be = max(CURVE, key=CURVE.get); RES["selected"] = {"epoch": be, "hold_mAP": CURVE[be], "epoch_at_edge": be in (1, EP)}
            m.load_state_dict(torch.load(f"{WORK}/ap72k_model_{TAG}_ep{be}.pt", map_location=dv)); t = time.time(); tz = logits(m, [fname("train2014", i) for i in TC]); RES["testc_pass_s"] = time.time() - t
            np.savez(OUT, **{f"hold_{e}": v for e, v in H_LOG.items()}, hold_ids=TR[Hi], testc=tz.astype(np.float32), testc_ids=TC, testc_epoch=be)
    RES["AP_params"] = int(sum(p.numel() for p in m.parameters()))
RES["decode_fallback"] = sum(b.fallback for b in BBS); RES["oom_halvings"] = sum(b.oom for b in BBS)
RES["gpu_max_alloc_GB"] = [torch.cuda.max_memory_allocated(d) / 1e9 for d in DEVS[:2]] if cuda else 0; RES["cpu_max_rss_GB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
RES["seconds_run17"] = round(time.time() - T0, 1); RES["status"] = RES.get("status") or ("OK" if not FAILED else "FAILED: " + ",".join(FAILED)); save17(); print("status", RES["status"], RES["seconds_run17"])
