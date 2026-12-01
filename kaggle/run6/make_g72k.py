"""CPU notebook: G scores of the 72k model from the stored sums. usage: python make_g72k.py <backbone> <owner>"""
import json, os, sys
bk, own = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."
R = json.load(open(f"{K}/full/out/mlcil-full-full-{bk}-merge/results_merge_full_{bk}.json")); lam = R["selected"]["2_cls+meanpatch"]["r_lam"]; NP = {"dino": 8, "dinov3b": 4}[bk]
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
src = f'BACKBONE = "{bk}"\nNPARTS = {NP}\nG_LAM = {lam!r}   # lambda chosen by the full COCO run (results_merge_full_{bk}.json)\n' + open(f"{H}/r6_gscores.py").read()
slug = f"mlcil-run6-g72k-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(src)], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
           "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{own}/mlcil-full-full-{bk}-p{a}{a + 1}" for a in range(0, NP, 2)] + [f"{own}/mlcil-run5-{bk}"]}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d, lam)
