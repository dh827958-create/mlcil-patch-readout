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
    # NB7: unused val, final continual states (needs NB1-448 and NB6 outputs of the same account)
    S1 = f"{H}/../../nb1/src"
    prot = re.search(r"^PROTOCOLS = \{.*?^\}", rd(f"{S6}/c0_config.py"), flags=re.M | re.S).group(0)
    cfg7 = re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', rd(f"{S1}/c0_config.py"), count=1, flags=re.M) + (
        '\n# NB7 overrides: unused val (complement of the seed-0 10k subset), 448 px, no patch storage\n'
        'IMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\nN_VAL = 10000\nMETA_SPLITS = [("val2014", N_VAL, True)]\nRESULT_TAG = "nb7"\n' + prot + "\n")
    cells7 = [cfg7, rd(f"{S1}/c1_setup.py"), rd(f"{S1}/c2_meta.py"), "%%writefile worker_nb1.py\n" + rd(f"{S1}/c3_worker.py"),
              "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), rd(f"{S6}/c7_confirm_cl.py")]
    d7 = f"{H}/../run7_{bk}"; os.makedirs(d7, exist_ok=True); slug7 = f"mlcil-nb7-cl-confirm-{bk}-448"
    json.dump({"cells": [cell(c) for c in cells7], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5},
              open(f"{d7}/{slug7}.ipynb", "w"), indent=1)
    json.dump({"id": f"{own}/{slug7}", "title": slug7, "code_file": f"{slug7}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
               "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3"],
               "kernel_sources": [f"{own}/mlcil-nb1-feat-{bk}-448", f"{own}/{slug}"], "competition_sources": []}, open(f"{d7}/kernel-metadata.json", "w"), indent=1)
    print("built", d7)

# ---- wave 1, account 1: continual run + ablations (2a, 2b, 2c) + WAC (3), DINOv2-reg 448 ----
PRED = '''# PREDICTIONS (fixed before running; not changed after seeing results)
# (2a) ablation: report only, no threshold.  (2b) L-own vs L-acc: report only, no threshold.  (2c) z,b from reference B: report only.
# (3)  U4-cl beats G-wac by at least +2 mAP on small objects and +3 on medium objects (unused val, final state), for every G-wac variant.
'''
import sys as _s
A1_OWN = _s.argv[1] if len(_s.argv) > 1 else "anbnhphan"; A1_ALT = A1_OWN != "anbnhphan"
cfg = re.sub(r'^BACKBONE = "\w+"', 'BACKBONE = "dino"', rd(f"{S6}/c0_config.py"), count=1, flags=re.M) + ('\nFEATS_HINT = "w1-extract-dino-448"\n' if A1_ALT else '\nFEATS_HINT = "nb1-feat-dino-448"\n') + 'RESULT_TAG = "w1a"\n'
cells = [PRED + cfg, rd(f"{S2}/c1_setup.py"), "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), "%%writefile worker_cl.py\n" + rd(f"{S6}/c3_worker_cl.py"),
         rd(f"{S6}/c8_w1_cl_ablate_wac.py"), rd(f"{S6}/c9_w1_ablate_a.py")]
d = f"{H}/../../wave/a1" + ("_" + A1_OWN if A1_ALT else ""); os.makedirs(d, exist_ok=True); slug = "mlcil-w1-a1-cl-ablate-wac-dino"
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"), indent=1)
json.dump({"id": f"{A1_OWN}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ([f"{A1_OWN}/mlcil-w1-extract-dino-448", f"{A1_OWN}/mlcil-w2-nb4-dino", f"{A1_OWN}/mlcil-w2-nb6-dino", f"{A1_OWN}/mlcil-w2-nb7-dino"] if A1_ALT else
                ["anbnhphan/mlcil-nb1-feat-dino-448", "anbnhphan/mlcil-nb4-union-dino-448", "anbnhphan/mlcil-nb6-continual-dino-448", "anbnhphan/mlcil-nb7-cl-confirm-dino-448"])},
          open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d)
