"""RUN 10 notebooks. usage: python make_r10.py <a9|p2|l18|b> <backbone> <owner> [lists]"""
import json, os, sys, base64, hashlib, subprocess, lzma
kind, bk, own = sys.argv[1:4]; DS = os.environ.get("R10_DATASET"); H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# RUN 12 S1: L[RP 8192]-dedup within 0.05 of joint (both protocols). S2 B0-C10: AP Seq-B - joint <= -5. S3 B0-C10: LP-G Seq-B - joint <= -3.
#  S4 B0-C10: L-dedup - best sequential AP (Seq-A / Seq-B) >= +2.
# RUN 11 C1: L[RP 8192] - AP-S >= 0 (18k, all, each backbone); AP-S - AP-L and L[RP 8192] - AP-M: numbers only.
# PREDICTIONS (fixed before running; group "all", each backbone):  A1 9k: L[RP 8192] - AP >= 0.   A2 18k: L[RP 8192] - AP >= -1.0.   A3 9k: AP - LP-G >= +1.0.
# Part B (G-RP(20000) with the PCA-256 patch head): numbers only.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False, 8), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True, 4)}; MODEL, PATCH, FP32, NP = SPEC[bk]
LF = sys.argv[4] if len(sys.argv) > 4 else f"{R}/data/full_coco_lists.npz"; LB = open(LF, "rb").read()
cfg = PRED + (f'import base64, lzma\nKIND = "{kind}"\nBACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nMODE = "full"\nNPARTS = {NP}\nIMG_SIZE = 448\nBATCH = 32\n'
              f'FEATS_HINT = "w1-extract-{bk}-448"\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
              f'LISTS_B64 = base64.b64encode(lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}"))).decode()   # lists file, lzma-packed\n')
f2 = rd(f"{K}/full/src/f2_merge.py"); r6 = rd(f"{K}/run6/r6_coco.py"); w = rd(f"{K}/nb1/src/c3_worker.py")
base = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py")]
r6s = "%%writefile r6_coco.py\n" + r6[r6.index("EPA = 300"): r6.index("XT = FEAT")] + "XT = FEAT\n"
ks = [f"{own}/mlcil-full-full-{bk}-p{a}{a + 1}" for a in range(0, NP, 2)]
if kind == "b":
    cells = base + ["%%writefile f2_merge.py\n" + f2[:f2.index("# ============ 5. run")] + "# ============ 5. run\n", r6s, "%%writefile r7.py\n" + rd(f"{K}/run7/r7.py"), rd(f"{H}/r10b.py")]; ks += [f"{own}/mlcil-run7-{bk}"]
else:
    cells = base + ["%%writefile f2_merge.py\n" + f2[:f2.index("# ============ 3.")] + "# ============ 3.\n",
                    "%%writefile worker_nb1.py\n" + w[:w.index('elif mode == "pcafit":')] + w[w.index('STATS["seconds"] = round(time.time() - t0, 1)'):],
                    "%%writefile r10_ap.py\n" + rd(f"{H}/r10_ap.py"), "%%writefile r10_worker.py\n" + rd(f"{H}/r10_worker.py"), r6s] + \
                   ([rd(f"{H}/r10.py")] if kind not in ("t9", "r11", "r12", "s", "g") else ["%%writefile r10.py\n" + rd(f"{H}/r10.py"), rd(f"{H}/r10t.py")] if kind == "t9" else ["%%writefile r10.py\n" + rd(f"{H}/r10.py"), rd(f"{H}/r10s.py")] if kind == "s" else ["%%writefile r10.py\n" + rd(f"{H}/r10.py"), "%%writefile r10g_worker.py\n" + rd(f"{H}/r10g_worker.py"), rd(f"{H}/r10g.py")] if kind == "g" else
                    (["%%writefile r10.py\n" + rd(f"{H}/r10.py"), "%%writefile r11_ap.py\n" + rd(f"{H}/r11_ap.py"), "%%writefile r11_worker.py\n" + rd(f"{H}/r11_worker.py"), rd(f"{H}/r11.py")] if kind == "r11" else
                     ["%%writefile r10.py\n" + rd(f"{H}/r10.py"), "%%writefile r12_worker.py\n" + rd(f"{H}/r12_worker.py"), rd(f"{H}/r12.py")]))
    ks += [f"{own}/mlcil-w1-extract-{bk}-448"] + ([f"{own}/mlcil-run10-a9-{bk}", f"{own}/mlcil-run10-p2-{bk}"] if kind == "l18" else [f"{own}/mlcil-run10-a9-{bk}"] if kind == "t9" else [f"{own}/mlcil-run10-a9-{bk}", f"{own}/mlcil-run10-p2-{bk}", f"{own}/mlcil-run10-l18-{bk}"] if kind in ("r11", "r12", "s", "g") else [])
if DS: cells = [cells[0], rd(f"{H}/prelude_ds.py")] + cells[1:]; ks = []
   # data from one flat private dataset of the target account
slug = (f"mlcil-run10s-{bk}" + ("-x" if DS else "")) if kind == "s" else (f"mlcil-gap1-{bk}" + ("-x" if DS else "")) if kind == "g" else f"mlcil-run11-{bk}" if kind == "r11" else f"mlcil-run12-{bk}" if kind == "r12" else f"mlcil-run10-{kind}-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"] + ([DS] if DS else []), "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
