"""RUN 16 notebooks. usage: python make_r16.py <h|b> <backbone> <owner>"""
import json, os, sys, base64, hashlib, subprocess, lzma
kind, bk, own = sys.argv[1:4]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# RUN 16 PREDICTIONS (fixed before running).
#  A (per-image gating, 10 settings): G1 oracle - first branch >= -1.0 in the 1-class group in >= 8/10 settings.  G2 best common rule - S >= +1.0 (1 class) in >= 7/10.
#      G3 best common rule - S >= -0.10 (all) in 10/10.  G4 best common rule >= first branch in all four class-count groups in >= 5/10.
#  B (Proposition 2, 9k): P1 median S-cosine(w_c, w_c^obj) >= 0.70 both backbones.  P2 Spearman(pi_c, cosine) > 0.  P3 mAP(w^obj) - mAP(w) (all) in [-1.0, +2.0].  P4 small: w^obj - w >= +1.0.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False, 8), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True, 4)}; MODEL, PATCH, FP32, NP = SPEC[bk]
w = rd(f"{K}/nb1/src/c3_worker.py"); W1 = "%%writefile worker_nb1.py\n" + w[:w.index('elif mode == "pcafit":')] + w[w.index('STATS["seconds"] = round(time.time() - t0, 1)'):]
LB = open(os.environ.get("R16_LISTS", f"{R}/data/full_coco_lists.npz"), "rb").read()
cfg = PRED + (f'import base64, lzma\nKIND = "{kind}"\nBACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nMODE = "full"\nNPARTS = {NP}\nIMG_SIZE = 448\nBATCH = 32\n'
              f'FEATS_HINT = "w1-extract-{bk}-448"\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
              f'LISTS_B64 = base64.b64encode(lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}"))).decode()   # lists file, lzma-packed\n')
f2 = rd(f"{K}/full/src/f2_merge.py"); r6 = rd(f"{K}/run6/r6_coco.py")
cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"),
         "%%writefile f2_merge.py\n" + f2[:f2.index("# ============ 3.")] + "# ============ 3.\n", W1, "%%writefile r6_coco.py\n" + r6[r6.index("EPA = 300"): r6.index("XT = FEAT")] + "XT = FEAT\n",
         "%%writefile r10_ap.py\n" + rd(f"{K}/run10/r10_ap.py"), "%%writefile r15_worker.py\n" + rd(f"{K}/run15/r15_worker.py"), "%%writefile r15_lib.py\n" + rd(f"{K}/run15/r15_lib.py"),
         "%%writefile r10.py\n" + rd(f"{K}/run10/r10.py"), rd(f"{H}/r16{kind}.py")]
pp = [f"{a}{a + 1}" for a in range(0, NP, 2)]
ks = [f"{own}/mlcil-full-full-{bk}-p{x}" for x in pp] + [f"{own}/mlcil-w1-extract-{bk}-448", f"{own}/mlcil-run10-a9-{bk}"]
if kind == "h": ks += [f"{own}/mlcil-run10-p2-{bk}", f"{own}/mlcil-run10-l18-{bk}"] + [f"{own}/mlcil-run9-{bk}-p{x}" for x in pp] + [f"{own}/mlcil-run9-{bk}-merge", f"{own}/mlcil-run5-{bk}"]
slug = f"mlcil-run16{kind}-{bk}"; d = os.environ.get("R16_OUT", f"{H}/run/{slug}"); os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"], "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"), len(ks), "inputs")
