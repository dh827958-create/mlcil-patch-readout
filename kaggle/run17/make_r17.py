"""RUN 17 notebooks. usage: python make_r17.py <pilot|train> <backbone> <owner> [lr] [resume-from owner/slug]"""
import json, os, sys, base64, hashlib, subprocess, lzma
kind, bk, own = sys.argv[1:4]; LR = float(sys.argv[4]) if len(sys.argv) > 4 else 3e-4; RESUME = sys.argv[5] if len(sys.argv) > 5 else None
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."; DS = os.environ.get("R17_DATASET")
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# RUN 17 PREDICTIONS (group all, both backbones): H1 AP - LP-G >= +3.0.  H2 main combination z(AP) + a z(L fit-only) - AP >= +0.5 with lower CI > 0.
#  H3 L fit-only - AP in [-3.0, -1.0].  H4 main combination - S[LP] >= +0.5.  H5 (5+ classes) main combination - AP >= +1.0.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True)}; MODEL, PATCH, FP32 = SPEC[bk]
LB = open(os.environ.get("R17_LISTS", f"{R}/data/full_coco_lists.npz"), "rb").read()
cfg = PRED + (f'import base64, lzma\nKIND = "{kind}"\nBACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nIMG_SIZE = 448\nLR = {LR}\nNPARTS = 8\n'
              f'COMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
              f'LISTS_B64 = base64.b64encode(lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}"))).decode()   # lists file, lzma-packed\n')
cells = [cfg] + ([rd(f"{K}/run10/prelude_ds.py")] if DS else []) + ["%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"),
                 "%%writefile r10_ap.py\n" + rd(f"{K}/run10/r10_ap.py"), "%%writefile r17_dec.py\n" + rd(f"{H}/r17_dec.py"), rd(f"{H}/r17.py")]
ks = ([f"{own}/mlcil-run10-a9-{bk}"] if kind == "pilot" and not DS else []) + ([RESUME] if RESUME else [])
slug = f"mlcil-run17-pilot-{bk}" if kind == "pilot" else f"mlcil-run17-{bk}-lr{int(round(LR * 1e4))}e4"
slug = slug + ("-r" if RESUME else ""); d = os.environ.get("R17_OUT", f"{H}/run/{slug}"); os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"] + ([DS] if DS else []), "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", slug, os.path.getsize(f"{d}/{slug}.ipynb"))
