"""RUN 6 notebooks. usage: python make_r6.py coco <backbone> <owner> [lists]   |   python make_r6.py o365 <backbone> <owner> [lists]"""
import json, os, sys, base64, hashlib, subprocess
kind, bk, own = sys.argv[1:4]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# PREDICTIONS (fixed before running), each backbone, group "all", test-C (COCO) or the Objects365 evaluation set:
#  Q1 LP-G - G grows with n; <= +1.0 for n <= 20k and >= +1.5 at n = 72k.   Q2 |LP-MSE - G| <= 0.3.   Q3 |G-std - G| <= 0.2.   Q4 |IRLS-5 - LP-G| <= 0.3.
#  Q5 on Objects365: LP-G - G <= +1.0.   G-w, U4[LP], S[LP] on Objects365: report only.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
if kind in ("coco", "p4", "p1fix"):
    LF = sys.argv[4] if len(sys.argv) > 4 else f"{R}/data/full_coco_lists.npz"; LB = open(LF, "rb").read(); NP = {"dino": 8, "dinov3b": 4}[bk]
    cfg = PRED + f'BACKBONE = "{bk}"\nMODE = "full"\nNPARTS = {NP}\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n'
    base = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"), "%%writefile f2_merge.py\n" + rd(f"{K}/full/src/f2_merge.py")]
    cells = base + ([rd(f"{H}/r6_coco.py")] if kind == "coco" else ["%%writefile r6_coco.py\n" + (lambda t: t[:t.index("# ================= P1 =================")] + "# ================= P1 =================\n")(rd(f"{H}/r6_coco.py")), rd(f"{H}/r6_p1fix.py")] if kind == "p1fix" else ["%%writefile r6_coco.py\n" + (lambda t: t[t.index("EPA = 300"): t.index("XT = FEAT")] + "XT = FEAT\n")(rd(f"{H}/r6_coco.py")), rd(f"{H}/r6_p4.py")])
    ks = [f"{own}/mlcil-full-full-{bk}-p{a}{a + 1}" for a in range(0, NP, 2)] + ([] if kind == "coco" else [f"{own}/mlcil-run6-coco-{bk}"] if kind == "p1fix" else [f"{own}/mlcil-full-full-{bk}-merge", f"{own}/mlcil-run5-{bk}"])
    ds = ["jeffaudi/coco-2014-dataset-for-yolov3"]; slug = f"mlcil-run6-{kind}-{bk}"
else:
    LF = sys.argv[4] if len(sys.argv) > 4 else f"{R}/data/o365_run3_lists_ids.npz"; LB = open(LF, "rb").read()
    SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True)}; MODEL, PATCH, FP32 = SPEC[bk]
    cfg = PRED + f'BACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nIMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n'
    cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile r3_main.py\n" + rd(f"{K}/run3/r3_main.py"), rd(f"{H}/r6_o365.py")]
    ks = [f"{own}/mlcil-run3-o365-{bk}"]; ds = ["jacoubreacher/obj365val"]; slug = f"mlcil-run6-o365-{bk}"
d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ds, "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
