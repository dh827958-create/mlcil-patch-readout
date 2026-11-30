"""RUN 4 linear probe notebooks (CPU). usage: python make_lp.py <backbone> <owner>"""
import json, os, sys, subprocess
bk, own = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
PRED = """# PREDICTIONS (fixed before running), each backbone, unused val:
#  L1: U4 - LP-G, medium >= +3.0   L2: U4 - LP-G, all >= +1.0   L3: U4[LP] - LP-G, medium >= +3.0   L4: U4[LP] - LP-G, all >= +1.0
#  L5: U4[LP] - LP-G, large >= -0.7.   LP-G - G: report only.
"""
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cfg = PRED + f'BACKBONE = "{bk}"\nFEATS_HINT = "w1-extract-{bk}-448"\nCOMMIT = "{COMMIT}"\n'
cells = [cfg, "%%writefile lib_nb2.py\n" + open(f"{K}/nb2/src/c2_lib.py").read(), open(f"{H}/lp.py").read()]
slug = f"mlcil-run4-lp-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
           "enable_internet": False, "dataset_sources": [], "competition_sources": [],
           "kernel_sources": [f"{own}/mlcil-w1-extract-{bk}-448", f"{own}/mlcil-w2-nb4-{bk}", f"{own}/mlcil-w2-nb6-{bk}", f"{own}/mlcil-w2-nb7-{bk}"]}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d)
