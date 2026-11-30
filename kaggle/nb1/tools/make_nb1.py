"""Build the three NB1 notebooks (one per backbone) from src/. usage: python make_nb1.py"""
import json, os, re
H = os.path.dirname(os.path.abspath(__file__)); SRC = f"{H}/../src"
ACC = {"dino": "anbnhphan", "sup": "nguyentphan", "mae": "testing36"}
def cell(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
RUNS = [(bk, own, 224) for bk, own in ACC.items()] + [("dino", ACC["dino"], 448), ("sup", ACC["sup"], 448)]
for bk, owner, res in RUNS:
    cfg = open(f"{SRC}/c0_config.py").read()
    cfg = re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', cfg, count=1, flags=re.M)
    if res != 224:
        cfg = re.sub(r'^IMG_SIZE = 224', f'IMG_SIZE = {res}', cfg, count=1, flags=re.M)
        cfg = re.sub(r'^BATCH = 128', 'BATCH = 32', cfg, count=1, flags=re.M)   # 4x tokens
        assert f"IMG_SIZE = {res}" in cfg and "BATCH = 32" in cfg
    suf = "" if res == 224 else f"-{res}"
    assert f'BACKBONE = "{bk}"' in cfg
    cells = [cell(cfg), cell(open(f"{SRC}/c1_setup.py").read()), cell(open(f"{SRC}/c2_meta.py").read()),
             cell("%%writefile worker_nb1.py\n" + open(f"{SRC}/c3_worker.py").read()), cell(open(f"{SRC}/c4_run.py").read())]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    d = f"{H}/../run_{bk}{suf}"; os.makedirs(d, exist_ok=True); slug = f"mlcil-nb1-feat-{bk}{suf}"
    json.dump(nb, open(f"{d}/{slug}.ipynb", "w"), indent=1)
    json.dump({"id": f"{owner}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"],
               "kernel_sources": [], "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d)
