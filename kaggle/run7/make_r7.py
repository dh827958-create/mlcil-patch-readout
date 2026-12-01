"""RUN 7 notebook. usage: python make_r7.py <backbone> <owner> [lists]"""
import json, os, sys, base64, hashlib, subprocess
bk, own = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); rd = lambda p: open(p).read()
PRED = """# PREDICTIONS (fixed before running), test-C, group "all":
#  T1 G-RP(10000) - G >= +1.0.   T2 G-RP(10000) - LP-G >= -1.0.   T3 S[RP] - G-RP(10000) >= +1.0.
#  T4 G-RP - G larger at 72k than at the smallest level.   T5 G-RP-dedup weights deviate from the batch fit by < 1e-5 relative.
#  S[RP] - S[LP] and the other D: report only.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
LF = sys.argv[3] if len(sys.argv) > 3 else f"{R}/data/full_coco_lists.npz"; LB = open(LF, "rb").read(); NP = {"dino": 8, "dinov3b": 4}[bk]
cfg = PRED + f'BACKBONE = "{bk}"\nMODE = "full"\nNPARTS = {NP}\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\nLISTS_B64 = "{base64.b64encode(LB).decode()}"\n'
r6 = rd(f"{K}/run6/r6_coco.py")
cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{K}/full/src/f0_common.py"), "%%writefile f2_merge.py\n" + (lambda t: t[:t.index("# ============ 5. run")] + "# ============ 5. run\n")(rd(f"{K}/full/src/f2_merge.py")),
         "%%writefile r6_coco.py\n" + r6[r6.index("EPA = 300"): r6.index("XT = FEAT")] + "XT = FEAT\n", rd(f"{H}/r7.py")]
ks = [f"{own}/mlcil-full-full-{bk}-p{a}{a + 1}" for a in range(0, NP, 2)] + [f"{own}/mlcil-run5-{bk}", f"{own}/mlcil-run6-p4-{bk}"]
slug = f"mlcil-run7-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"], "kernel_sources": ks, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, os.path.getsize(f"{d}/{slug}.ipynb"))
