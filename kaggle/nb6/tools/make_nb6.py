"""Build NB6 (continual U4) for DINOv2 and ViT-sup."""
import json, os, re
H = os.path.dirname(os.path.abspath(__file__)); S6 = f"{H}/../src"; S2 = f"{H}/../../nb2/src"
ACC = {"dino": "anbnhphan", "sup": "nguyentphan"}
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read()
for bk, own in ACC.items():
    cfg = re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', rd(f"{S6}/c0_config.py"), count=1, flags=re.M); assert f'BACKBONE = "{bk}"' in cfg
    cells = [cfg, rd(f"{S2}/c1_setup.py"), "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), "%%writefile worker_cl.py\n" + rd(f"{S6}/c3_worker_cl.py"), rd(f"{S6}/c4_run_cl.py")]
    d = f"{H}/../run_{bk}"; os.makedirs(d, exist_ok=True); slug = f"mlcil-nb6-continual-{bk}-448"
    json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5},
              open(f"{d}/{slug}.ipynb", "w"), indent=1)
    json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
               "kernel_sources": [f"{own}/mlcil-nb1-feat-{bk}-448", f"{own}/mlcil-nb4-union-{bk}-448"], "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d)
