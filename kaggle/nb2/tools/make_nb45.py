"""Build NB4 (union test, Part A) and NB5 (unused-val confirmation, Part B) for DINOv2 and ViT-sup at 448 px."""
import json, os, re
H = os.path.dirname(os.path.abspath(__file__)); S2 = f"{H}/../src"; S1 = f"{H}/../../nb1/src"
ACC = {"dino": "anbnhphan", "sup": "nguyentphan"}
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read()
def setbk(cfg, bk):
    cfg = re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', cfg, count=1, flags=re.M); assert f'BACKBONE = "{bk}"' in cfg; return cfg
def write(d, slug, owner, cells, kernels, datasets):
    os.makedirs(d, exist_ok=True)
    json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
               "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"), indent=1)
    json.dump({"id": f"{owner}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": datasets, "kernel_sources": kernels, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d)
for bk, own in ACC.items():
    cfg4 = setbk(rd(f"{S2}/c0_config.py"), bk) + '\n# NB4 overrides\nHOLDOUT_FRAC = 0.20          # 20% holdout (was 10%: weight selection was noisy)\nPATCH_DIMS = [256]\nIMG_RES = 448\nRESULT_TAG = "nb4"\n'
    write(f"{H}/../../nb4/run_{bk}", f"mlcil-nb4-union-{bk}-448", own,
          [cfg4, rd(f"{S2}/c1_setup.py"), "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), "%%writefile worker_nb2.py\n" + rd(f"{S2}/c3_worker.py"), rd(f"{S2}/c4_union.py")],
          [f"{own}/mlcil-nb1-feat-{bk}-448"], [])
    cfg5 = setbk(rd(f"{S1}/c0_config.py"), bk) + ('\n# NB5 overrides: unused val (complement of the seed-0 10k subset), 448 px, no patch storage\n'
            'IMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\nN_VAL = 10000\nMETA_SPLITS = [("val2014", N_VAL, True)]\nRESULT_TAG = "nb5"\n')
    write(f"{H}/../../nb5/run_{bk}", f"mlcil-nb5-confirm-{bk}-448", own,
          [cfg5, rd(f"{S1}/c1_setup.py"), rd(f"{S1}/c2_meta.py"), "%%writefile worker_nb1.py\n" + rd(f"{S1}/c3_worker.py"),
           "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), rd(f"{S2}/c5_confirm.py")],
          [f"{own}/mlcil-nb1-feat-{bk}-448", f"{own}/mlcil-nb4-union-{bk}-448"], ["jeffaudi/coco-2014-dataset-for-yolov3"])
