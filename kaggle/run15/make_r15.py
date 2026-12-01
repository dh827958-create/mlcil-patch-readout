"""RUN 15 notebooks. usage: python make_r15.py <a|b|csave0|csave1|ctrain> <backbone> <owner>"""
import json, os, sys, base64, hashlib, subprocess, lzma
kind, bk, own = sys.argv[1:4]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# RUN 15 PREDICTIONS (fixed before running).
#  A (COCO 18k, seeds 0/1/2 of W): A1 SD over seeds of L[RP 8192] (all) <= 0.15, both backbones.  A2 max - min of z(AP)+z(L) (all) <= 0.20, both backbones.
#      A3 every seed: z(AP)+z(L) - AP > 0 and lower CI bound > 0.
#  B (DINOv2-L/14 reg, COCO 18k): B1 L[V3] - LP-G >= +3.0.  B2 L[V3] - L[V0] >= +4.0.  B3 S[LP] - LP-G >= +3.0.
#      B4 L[V3] - LP-G increases monotonically with the number of classes and (5+) - (1) >= +5.0.  B5 LP-G(1 class) - LP-G(5+) >= +12.0.
#  C (Objects365, both backbones): C1 z(AP)+z(L) - AP >= +1.0 with lower CI bound > 0.  C2 L - AP >= -1.0.  C3 AP - LP-G >= +3.0.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False, 8), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True, 4)}; MODEL, PATCH, FP32, NP = SPEC[bk]; BATCH = 32
if kind == "b": assert bk == "dino"; MODEL, BATCH = "vit_large_patch14_reg4_dinov2.lvd142m", 16
w = rd(f"{K}/nb1/src/c3_worker.py"); W1 = "%%writefile worker_nb1.py\n" + w[:w.index('elif mode == "pcafit":')] + w[w.index('STATS["seconds"] = round(time.time() - t0, 1)'):]
LIBS = ["%%writefile r10_ap.py\n" + rd(f"{K}/run10/r10_ap.py"), "%%writefile r15_worker.py\n" + rd(f"{H}/r15_worker.py"), "%%writefile r15_lib.py\n" + rd(f"{H}/r15_lib.py"), "%%writefile r10.py\n" + rd(f"{K}/run10/r10.py")]
if kind in ("a", "b"):
    LB = open(os.environ.get("R15_LISTS", f"{R}/data/full_coco_lists.npz"), "rb").read()
    cfg = PRED + (f'import base64, lzma\nKIND = "{kind}"\nBACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nMODE = "full"\nNPARTS = {NP}\nIMG_SIZE = 448\nBATCH = {BATCH}\n'
                  f'FEATS_HINT = "w1-extract-{bk}-448"\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
                  f'LISTS_B64 = base64.b64encode(lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}"))).decode()   # lists file, lzma-packed\n')
    f2 = rd(f"{K}/full/src/f2_merge.py"); r6 = rd(f"{K}/run6/r6_coco.py")
    cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"),
             "%%writefile f2_merge.py\n" + f2[:f2.index("# ============ 3.")] + "# ============ 3.\n", W1,
             "%%writefile r6_coco.py\n" + r6[r6.index("EPA = 300"): r6.index("XT = FEAT")] + "XT = FEAT\n"] + LIBS + [rd(f"{H}/r15{kind}.py")]
    ks = [f"{own}/mlcil-full-full-{bk}-p{a}{a + 1}" for a in range(0, NP, 2)] + [f"{own}/mlcil-w1-extract-{bk}-448"]
    if kind == "a": ks += [f"{own}/mlcil-run10-a9-{bk}", f"{own}/mlcil-run10-p2-{bk}", f"{own}/mlcil-run10-l18-{bk}"]
    ds = ["jeffaudi/coco-2014-dataset-for-yolov3"]; slug = f"mlcil-run15a-{bk}" if kind == "a" else "mlcil-run15b-dinov2l"
else:
    LB = open(os.environ.get("R15_LISTS", f"{R}/data/o365_run3_lists_ids.npz"), "rb").read()
    cfg = PRED + f'KIND = "{kind}"\nBACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nIMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n'
    cfg = cfg.replace("IMG_SIZE = 448", "IMG_SIZE = 224\nMINPOS = 1") if os.environ.get("R15_DRY224") else cfg
    cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile r3_main.py\n" + rd(f"{K}/run3/r3_main.py"), "%%writefile r6_o365.py\n" + rd(f"{K}/run6/r6_o365.py"), W1] + LIBS + [rd(f"{H}/r15c.py")]
    ks = [f"{own}/mlcil-run3-o365-{bk}", f"{own}/mlcil-run6-o365-{bk}"] + ([f"{own}/mlcil-run15c-csave0-{bk}", f"{own}/mlcil-run15c-csave1-{bk}", f"{own}/mlcil-run9-o365-{bk}"] if kind == "ctrain" else [f"{own}/mlcil-run15c-csave0-{bk}"] if kind == "ctrain10" else [])
    ds = ["jacoubreacher/obj365val"]; slug = f"mlcil-run15c-{kind}-{bk}"
d = os.environ.get("R15_OUT", f"{H}/run/{slug}"); os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ds, "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
