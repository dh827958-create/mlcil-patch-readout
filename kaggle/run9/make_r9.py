"""RUN 9 notebooks. usage: python make_r9.py <part|merge|o365> <backbone> <owner> [parts e.g. 0,1] [lists]"""
import json, os, sys, base64, hashlib, subprocess, lzma
kind, bk, own = sys.argv[1:4]; PARTS = [int(x) for x in sys.argv[4].split(",")] if kind == "part" else None; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# PREDICTIONS (fixed before running; group "all", each backbone). COCO 72k test-C: N1 L[RP 8192] - LP-G >= 0.  N2 L[RP 8192] - L[V0] >= +4.0.
#  N3 S[LP] with L[RP 8192] - S[LP] with L[V0] >= +0.5.  N4 incremental (dedup) vs batch: mAP within 0.05 and weights within 1e-3 relative, both protocols.
#  Objects365: N5 L[RP 8192] - L[V0] >= +2.0.  N6 S[LP] with L[RP 8192] - S[LP] with L[V0] >= +0.5.  L[RP 8192] - LP-G on Objects365, U4 - S: numbers only.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False, 8), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True, 4)}; MODEL, PATCH, FP32, NP = SPEC[bk]
w = rd(f"{K}/nb1/src/c3_worker.py"); W1 = "%%writefile worker_nb1.py\n" + w[:w.index('elif mode == "pcafit":')] + w[w.index('STATS["seconds"] = round(time.time() - t0, 1)'):]
if kind in ("part", "merge"):
    LF = sys.argv[5] if len(sys.argv) > 5 else f"{R}/data/full_coco_lists.npz"; LB = open(LF, "rb").read()
    cfg = PRED + (f'import base64, lzma\nBACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nMODE = "full"\nNPARTS = {NP}\nIMG_SIZE = 448\nBATCH = 32\nFEATS_HINT = "w1-extract-{bk}-448"\n'
                  + (f"PARTS = {PARTS}\n" if PARTS else "") + f'COMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
                  f'LISTS_B64 = base64.b64encode(lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}"))).decode()   # lists file, lzma-packed\n')
    f2 = rd(f"{K}/full/src/f2_merge.py"); r6 = rd(f"{K}/run6/r6_coco.py")
    if kind == "part":
        cells = [cfg, W1, "%%writefile r9_worker.py\n" + rd(f"{H}/r9_worker.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"), rd(f"{H}/r9_part.py")]
        ks = []; slug = f"mlcil-run9-{bk}-p{''.join(map(str, PARTS))}"
    else:
        cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"),
                 "%%writefile f2_merge.py\n" + f2[:f2.index("# ============ 3.")] + "# ============ 3.\n", W1, "%%writefile r8_worker.py\n" + rd(f"{K}/run8/r8_worker.py"),
                 "%%writefile r6_coco.py\n" + r6[r6.index("EPA = 300"): r6.index("XT = FEAT")] + "XT = FEAT\n", rd(f"{H}/r9_merge.py")]
        pp = [f"{a}{a + 1}" for a in range(0, NP, 2)]
        ks = [f"{own}/mlcil-full-full-{bk}-p{x}" for x in pp] + [f"{own}/mlcil-run9-{bk}-p{x}" for x in pp] + [f"{own}/mlcil-w1-extract-{bk}-448", f"{own}/mlcil-run5-{bk}", f"{own}/mlcil-full-full-{bk}-merge"]
        slug = f"mlcil-run9-{bk}-merge"
    ds = ["jeffaudi/coco-2014-dataset-for-yolov3"]
else:
    LF = sys.argv[4] if len(sys.argv) > 4 else f"{R}/data/o365_run3_lists_ids.npz"; LB = open(LF, "rb").read()
    cfg = PRED + f'BACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nIMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n'
    cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile r3_main.py\n" + rd(f"{K}/run3/r3_main.py"), "%%writefile r6_o365.py\n" + rd(f"{K}/run6/r6_o365.py"),
             W1, "%%writefile r8_worker.py\n" + rd(f"{K}/run8/r8_worker.py"), "%%writefile r9_worker.py\n" + rd(f"{H}/r9_worker.py"), rd(f"{H}/r9_o365.py")]
    ks = [f"{own}/mlcil-run3-o365-{bk}", f"{own}/mlcil-run6-o365-{bk}"]; ds = ["jacoubreacher/obj365val"]; slug = f"mlcil-run9-o365-{bk}"
d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ds, "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
