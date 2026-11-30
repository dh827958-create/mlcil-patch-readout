"""M1-M4 separation measures, one notebook per backbone. usage: python make_m14.py <backbone> <owner> <patch> [nb4 dataset slug instead of the kernel output]"""
import json, os, sys
bk, own, ps = sys.argv[1], sys.argv[2], int(sys.argv[3]); NB4DS = sys.argv[4] if len(sys.argv) > 4 else None
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read()
cfg = (f'''# M1-M4: separation between the global source (G) and the local source (L). Backbones: DINOv2-B/14 reg, DINOv3-B/16, ViT-B/16 sup in21k, SigLIP 2 B/16.
# PREDICTION (fixed before running; verdict printed by the aggregation over the four notebooks):
#  vs the two backbones WITHOUT a gain (ViT-sup, SigLIP 2), the two WITH a gain (DINOv2-B, DINOv3-B) have: M1 lower; M2 positive-pair correlation lower
#  and share of G misses caught by L higher; M3 hit rate higher; M4 accuracy higher. A measure is ĐÚNG when both gain backbones lie on the same side
#  of both no-gain backbones.
BACKBONE = "{bk}"\nPATCH = {ps}\nFEATS_HINT = "w1-extract-{bk}-448"\n''')
cells = [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), rd(f"{K}/nb6/src/c11_m1m4.py")]
d = f"{H}/m14/{bk}"; os.makedirs(d, exist_ok=True); slug = f"mlcil-m14-{bk}"
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"), indent=1)
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"] + ([NB4DS] if NB4DS else []), "competition_sources": [],
           "kernel_sources": [f"{own}/mlcil-w1-extract-{bk}-448"] + ([] if NB4DS else [f"{own}/mlcil-w2-nb4-{bk}"])}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d)
