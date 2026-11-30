"""M1-M4 separation measures, one notebook per backbone. usage: python make_m14.py <backbone> <owner> <patch> <nb4 frozen.json>"""
import json, os, sys
bk, own, ps, fj = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read()
p = json.load(open(fj))["params"]["0"]; PRM = {k: p[k] for k in ["L_k", "L_eps", "G_lam", "U4_b"]}
cfg = (f'''# M1-M4 (wave 1). PREDICTION (fixed before running, from the spec): DINOv2 has LOWER M1 and M2 and HIGHER M3 and M4 than ViT-sup;
# MAE lowest on M4 (MAE not run: no 448 px features -> recorded as skipped). Report only otherwise.
BACKBONE = "{bk}"\nPATCH = {ps}\nFEATS_HINT = "w1-extract-{bk}-448"\nPRM = {json.dumps(PRM)}   # NB4 seed 0 (frozen.json), not re-selected\n''')
cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), rd(f"{K}/nb6/src/c11_m1m4.py")]
d = f"{H}/m14/{bk}"; os.makedirs(d, exist_ok=True); slug = f"mlcil-m14-{bk}"
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"), indent=1)
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"], "competition_sources": [],
           "kernel_sources": [f"{own}/mlcil-w1-extract-{bk}-448"]}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, PRM)
