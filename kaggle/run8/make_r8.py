"""RUN 8 notebook (backbone re-run on the 18k level). usage: python make_r8.py <backbone> <owner> [lists]"""
import json, os, sys, base64, hashlib, subprocess
bk, own = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# PREDICTIONS (fixed before running; 18k level, group "all" unless stated, each backbone):
#  E1 L[V2] - L[V0] >= +1.0.   E2 L[V3, 8192] - L[V2] >= +0.5.   E3 L[V2] - L[V0] on medium objects >= +1.0.
#  E4 S with the best L variant - S with V0 >= +0.5.   Gain 9k -> 18k of S[LP]: report only.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False, 8), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True, 4)}; MODEL, PATCH, FP32, NP = SPEC[bk]
LF = sys.argv[3] if len(sys.argv) > 3 else f"{R}/data/full_coco_lists.npz"; LB = open(LF, "rb").read()
cfg = PRED + (f'BACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nMODE = "full"\nNPARTS = {NP}\nIMG_SIZE = 448\nBATCH = 32\nFEATS_HINT = "w1-extract-{bk}-448"\n'
              f'COMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n')
f2 = rd(f"{K}/full/src/f2_merge.py"); r6 = rd(f"{K}/run6/r6_coco.py")
cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"),
         "%%writefile f2_merge.py\n" + f2[:f2.index("# ============ 3.")] + "# ============ 3.\n", "%%writefile worker_nb1.py\n" + (lambda w: w[:w.index('elif mode == "pcafit":')] + w[w.index('STATS["seconds"] = round(time.time() - t0, 1)'):])(rd(f"{K}/nb1/src/c3_worker.py")),
         "%%writefile r8_worker.py\n" + rd(f"{H}/r8_worker.py"), "%%writefile r6_coco.py\n" + r6[r6.index("EPA = 300"): r6.index("XT = FEAT")] + "XT = FEAT\n", rd(f"{H}/r8.py")]
ks = [f"{own}/mlcil-full-full-{bk}-p{a}{a + 1}" for a in range(0, NP, 2)] + [f"{own}/mlcil-w1-extract-{bk}-448", f"{own}/mlcil-run6-p4-{bk}"]
slug = f"mlcil-run8-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"], "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
