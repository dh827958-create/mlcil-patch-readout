import os, sys, json, time, glob, subprocess, threading, traceback, shutil
from collections import defaultdict
import numpy as np
DRYRUN = os.environ.get("NB1_DRYRUN") == "1"
WORK = os.environ.get("NB1_WORK", "/kaggle/working")
INPUT = os.environ.get("NB1_INPUT", "/kaggle/input")
os.chdir(WORK)
if not DRYRUN:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
import torch, timm
print("torch", torch.__version__, "timm", timm.__version__, "gpus", torch.cuda.device_count())

# name, create kwargs. img_size != native -> timm resamples the absolute position embedding when loading the checkpoint
# (bicubic); the self-check asserts the resulting token count (DINOv2/14: 224->256, 448->1024; ViT/16: 224->196, 448->784).
BACKBONES = {
    "dino": ("vit_base_patch14_reg4_dinov2.lvd142m", {"img_size": IMG_SIZE}),
    "sup": ("vit_base_patch16_224.augreg_in21k", {"img_size": IMG_SIZE} if IMG_SIZE != 224 else {}),
    "mae": ("vit_base_patch16_224.mae", {"img_size": IMG_SIZE} if IMG_SIZE != 224 else {}),
    # wave 1 backbones. "global" token: CLS when the model has one (registers dropped); SigLIP 2 has no CLS -> MAP attention-pool output.
    "dinov2s": ("vit_small_patch14_reg4_dinov2.lvd142m", {"img_size": IMG_SIZE}),
    "dinov2l": ("vit_large_patch14_reg4_dinov2.lvd142m", {"img_size": IMG_SIZE}),
    "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", {"img_size": IMG_SIZE}),
    "dino1b": ("vit_base_patch16_224.dino", {"img_size": IMG_SIZE}),
    "ibotb": ("ibot:vit_base_patch16_224", {"img_size": IMG_SIZE}),          # official iBOT ViT-B/16 teacher checkpoint
    "siglip2b": ("vit_base_patch16_siglip_224.v2_webli", {"img_size": IMG_SIZE}),
}
FP32_BACKBONES = {"dinov3b"}   # DINOv3 overflows fp16 (inf activations on some images) -> run in fp32
IBOT_URL = "https://lf3-nlp-opensource.bytetos.com/obj/nlp-opensource/archive/2022/ibot/vitb_16/checkpoint_teacher.pth"
N_GPU = len(GPU_IDS)
if not DRYRUN:
    assert torch.cuda.device_count() >= max(GPU_IDS) + 1, f"need GPUs {GPU_IDS}"
OUT = f"{WORK}/feats_{BACKBONE}"
os.makedirs(OUT, exist_ok=True)
RES = {"backbone": BACKBONE, "model": BACKBONES[BACKBONE][0], "dryrun": DRYRUN,
       "config": dict(N_TRAIN=N_TRAIN, N_VAL=N_VAL, SUBSET_SEED=SUBSET_SEED, PCA_DIM=PCA_DIM,
                      PCA_FIT_IMGS=PCA_FIT_IMGS, IMG_SIZE=IMG_SIZE, BATCH=BATCH),
       "versions": {"torch": torch.__version__, "timm": timm.__version__},
       "data": {}, "checks": {}, "timings": {}, "workers": {}, "failed": [], "notes": []}
FAILED = RES["failed"]

TAG = globals().get("RESULT_TAG", "nb1")
def save_res():
    json.dump(RES, open(f"{WORK}/results_{TAG}_{BACKBONE}.json", "w"), indent=1, default=float)

class guard:
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.time(); print(f"\n=== {self.name}", flush=True)
    def __exit__(self, et, e, tb):
        RES["timings"][self.name] = round(time.time() - self.t, 1)
        if et is not None:
            traceback.print_exception(et, e, tb); FAILED.append(self.name)
        save_res(); return et is not None and et is not KeyboardInterrupt

def find_ann(split):
    c = sorted(glob.glob(f"{INPUT}/**/instances_{split}.json", recursive=True))
    assert c, f"instances_{split}.json not found under {INPUT}"
    if len(c) > 1: print("WARNING several annotation files, using", c[0], c)
    return c[0]

def find_imgdir(split):
    # several dirs may be named train2014 (e.g. YOLO labels/); keep the one holding .jpg files
    c = [d for d in sorted(glob.glob(f"{INPUT}/**/{split}", recursive=True)) if os.path.isdir(d)]
    c = [d for d in c if any(f.endswith(".jpg") for f in os.listdir(d)[:50])]
    assert c, f"no image dir {split} under {INPUT}"
    if len(c) > 1: print("WARNING several image dirs, using", c[0], c)
    return c[0]

ANN = {s: find_ann(s) for s in ["train2014", "val2014"]}
IMGDIR = {s: find_imgdir(s) for s in ["train2014", "val2014"]}
RES["data"]["paths"] = {"ann": ANN, "img": IMGDIR}
print(json.dumps(RES["data"]["paths"], indent=1))
