"""RUN 18 notebooks (data from one private dataset of the RUN 10 a9 outputs). usage: R18_DATASET=<owner/slug> python make_r18.py <backbone> <owner>"""
import json, os, sys, base64, hashlib, subprocess, lzma
bk, own = sys.argv[1:3]; DS = os.environ["R18_DATASET"]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# RUN 18 PREDICTIONS (fixed before running; test-C, selected variant per version).
#  P1 median S-cosine(refined w_c, w_c^obj) >= 0.70.  P2 R = (ref - w) / (w^obj - w), patch alone, 1-class group, in [30 %, 60 %].
#  P3 small-object mAP drops, by less than the box version (-3.69 / -6.43).  P4 patch alone, all: ref - w in [-0.3, +1.0].  P5 Ridge+PB: drop <= 0.1.
#  P6 |L - G| <= 0.3.  P7 round 2 adds < 0.3 over round 1.  P8 L incremental = one-shot solve, mAP diff < 1e-3.
#  Stop threshold (both backbones): R >= 50 % and all-group change >= 0 for patch alone and Ridge+PB. Stop either way.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False, 8), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True, 4)}; MODEL, PATCH, FP32, NP = SPEC[bk]
w = rd(f"{K}/nb1/src/c3_worker.py"); W1 = "%%writefile worker_nb1.py\n" + w[:w.index('elif mode == "pcafit":')] + w[w.index('STATS["seconds"] = round(time.time() - t0, 1)'):]
LB = open(os.environ.get("R18_LISTS", f"{R}/data/full_coco_lists.npz"), "rb").read()
cfg = PRED + (f'import base64, lzma\nKIND = "b"\nBACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nMODE = "full"\nNPARTS = {NP}\nIMG_SIZE = 448\nBATCH = 32\n'
              f'FEATS_HINT = "w1-extract-{bk}-448"\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
              f'LISTS_B64 = base64.b64encode(lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}"))).decode()   # lists file, lzma-packed\n')
f2 = rd(f"{K}/full/src/f2_merge.py"); r6 = rd(f"{K}/run6/r6_coco.py")
cells = [cfg, rd(f"{K}/run10/prelude_ds.py"), "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"),
         "%%writefile f2_merge.py\n" + f2[:f2.index("# ============ 3.")] + "# ============ 3.\n", W1, "%%writefile r6_coco.py\n" + r6[r6.index("EPA = 300"): r6.index("XT = FEAT")] + "XT = FEAT\n",
         "%%writefile r10_ap.py\n" + rd(f"{K}/run10/r10_ap.py"), "%%writefile r15_worker.py\n" + rd(f"{K}/run15/r15_worker.py"), "%%writefile r15_lib.py\n" + rd(f"{K}/run15/r15_lib.py"),
         "%%writefile r10.py\n" + rd(f"{K}/run10/r10.py"), rd(f"{H}/r18.py")]
slug = f"mlcil-run18-{bk}"; d = os.environ.get("R18_OUT", f"{H}/run/{slug}"); os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3", DS], "kernel_sources": [], "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
