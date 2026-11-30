"""Build wave-1 extraction notebooks (one per new backbone): pilot 300 images -> gate -> full run, 448 px, both GPUs."""
import json, os, re, sys
H = os.path.dirname(os.path.abspath(__file__)); S1 = f"{H}/../../nb1/src"
JOBS = {"dinov2s": ("pmaiiiii", 14), "dinov3b": ("pmaiiiii", 16), "ibotb": ("nlnk1607", 16), "dino1b": ("dyhngg", 16), "siglip2b": ("emmdua", 16), "dino": ("emmdua", 14), "sup": ("nlnk1607", 16)}   # sup: ViT-sup 448 for M1-M4 (account 2 busy); dino: re-extract DINOv2-B reg (account 1 busy)
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read()
for bk, (own, ps) in JOBS.items():
    cfg = re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', rd(f"{S1}/c0_config.py"), count=1, flags=re.M)
    cfg += ('\n# wave-1 overrides\nIMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\n'
            'import os as _os, json as _json\nglobals().update(_json.loads(_os.environ.get("NB1_OVERRIDE", "{}")))   # pilot overrides\n')
    main = cfg + "\n" + rd(f"{S1}/c1_setup.py") + "\n" + rd(f"{S1}/c2_meta.py") + "\n" + rd(f"{S1}/c4_run.py")
    cells = [f'BACKBONE = "{bk}"\nPATCH = {ps}\n',
             "%%writefile /kaggle/working/worker_nb1.py\n" + rd(f"{S1}/c3_worker.py"),
             "%%writefile /kaggle/working/_extract_main.py\n" + main,
             "import shutil, os\nfor d in ['/kaggle/working/_pilot']: os.makedirs(d, exist_ok=True); shutil.copy('/kaggle/working/worker_nb1.py', d)\n" + rd(f"{H}/launcher.py")]
    d = f"{H}/run_{bk}"; os.makedirs(d, exist_ok=True); slug = f"mlcil-w1-extract-{bk}-448"
    json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5},
              open(f"{d}/{slug}.ipynb", "w"), indent=1)
    json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"],
               "kernel_sources": [], "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d, own)
