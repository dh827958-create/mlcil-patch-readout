"""Build NB2 notebooks (one per backbone, same account as its NB1). usage: python make_nb2.py"""
import json, os, re
H = os.path.dirname(os.path.abspath(__file__)); SRC = f"{H}/../src"
ACC = {"dino": "anbnhphan", "sup": "nguyentphan", "mae": "testing36"}
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
VARIANTS = {"": None, "-d128": "[128]"}   # "-d128": patch methods on the first 128 PCA components only (main dim 128)
# resolution test: (1),(2),(4),(6),(8a) at 224 and 448, patch PCA-256, DINOv2 and ViT-sup only
RES_RUNS = [(bk, ACC[bk], r) for bk in ["dino", "sup"] for r in [224, 448]]
JOBS = [(bk, own, suf, pd, f"mlcil-nb2-gonogo-{bk}{suf}", f"mlcil-nb1-feat-{bk}", None) for (bk, own), (suf, pd) in [(a, v) for a in ACC.items() for v in VARIANTS.items()]]
JOBS += [(bk, own, f"-res{r}", "[256]", f"mlcil-nb2-res-{bk}-{r}", f"mlcil-nb1-feat-{bk}" + ("" if r == 224 else f"-{r}"), r) for bk, own, r in RES_RUNS]
for bk, owner, suf, pd, slug, nb1, res in JOBS:
    cfg = re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', open(f"{SRC}/c0_config.py").read(), count=1, flags=re.M)
    if pd: cfg = re.sub(r'^PATCH_DIMS = None', f'PATCH_DIMS = {pd}', cfg, count=1, flags=re.M); assert f"PATCH_DIMS = {pd}" in cfg
    if res:
        for a, b in [("RUN_M3 = True", "RUN_M3 = False"), ("RUN_M5 = True", "RUN_M5 = False"), ("RUN_M7 = True", "RUN_M7 = False")]:
            assert cfg.count(a) == 1; cfg = cfg.replace(a, b)
    assert f'BACKBONE = "{bk}"' in cfg
    cells = [cell(cfg), cell(open(f"{SRC}/c1_setup.py").read()), cell("%%writefile lib_nb2.py\n" + open(f"{SRC}/c2_lib.py").read()),
             cell("%%writefile worker_nb2.py\n" + open(f"{SRC}/c3_worker.py").read()), cell(open(f"{SRC}/c4_run.py").read())]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    d = f"{H}/../run_{bk}{suf}"; os.makedirs(d, exist_ok=True)
    json.dump(nb, open(f"{d}/{slug}.ipynb", "w"), indent=1)
    json.dump({"id": f"{owner}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": [], "kernel_sources": [f"{owner}/{nb1}"], "competition_sources": []},
              open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d)
