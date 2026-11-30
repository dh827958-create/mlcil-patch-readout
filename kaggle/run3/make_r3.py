"""RUN 3 notebooks (one per backbone, 2 GPUs). usage: python make_r3.py <backbone> <owner> [lists.npz]"""
import json, os, sys, base64, hashlib, subprocess
bk, own = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
LF = sys.argv[3] if len(sys.argv) > 3 else f"{R}/data/o365_run3_lists_ids.npz"; LB = open(LF, "rb").read()
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True)}; MODEL, PATCH, FP32 = SPEC[bk]
PRED = """# PREDICTIONS (fixed before running), each backbone, Objects365 evaluation set, U4 - G:
#  O1 medium >= +2.0   O2 not-largest >= +1.5   O3 all >= +1.0   O4 large >= -0.7   O5 U4 >= S on all.   small: report only.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cfg = PRED + f'BACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nIMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n'
cells = [cfg, "%%writefile worker_nb1.py\n" + open(f"{K}/nb1/src/c3_worker.py").read(), "%%writefile lib_nb2.py\n" + open(f"{K}/nb2/src/c2_lib.py").read(), open(f"{H}/r3_main.py").read()]
slug = f"mlcil-run3-o365-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jacoubreacher/obj365val"], "kernel_sources": [], "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d)
