"""RUN 5 notebooks (GPU, one per backbone). usage: python make_r5.py <backbone> <owner> [lists.npz]"""
import json, os, sys, base64, hashlib, subprocess
bk, own = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
LF = sys.argv[3] if len(sys.argv) > 3 else f"{R}/data/full_coco_lists.npz"; LB = open(LF, "rb").read()
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); NPARTS = {"dino": 8, "dinov3b": 4}[bk]
PRED = """# PREDICTIONS (fixed before running), each backbone, test-C:
#  F1 U4[LP] - LP-G medium >= +3.0   F2 U4[LP] - LP-G all >= +1.0   F3 U4 - LP-G all >= +0.7   F4 U4[LP] - LP-G large >= -2.0   (U4[LP] - S[LP]: report only)
#  B: U4 - G (all) changes by less than 0.2 mAP between the old and the extended grid.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cfg = PRED + f'BACKBONE = "{bk}"\nMODE = "full"\nNPARTS = {NPARTS}\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n'
rd = lambda p: open(p).read()
cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"), "%%writefile f2_merge.py\n" + rd(f"{K}/full/src/f2_merge.py"), rd(f"{H}/r5.py")]
slug = f"mlcil-run5-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
parts = [f"{own}/mlcil-full-full-{bk}-p{a}{a + 1}" for a in range(0, NPARTS, 2)]
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"], "competition_sources": [],
           "kernel_sources": parts + [f"{own}/mlcil-w1-extract-{bk}-448", f"{own}/mlcil-w2-nb7-{bk}", f"{own}/mlcil-full-full-{bk}-merge"]}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
