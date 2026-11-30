"""Wave 2 chain for one new backbone on its own account: NB4 (non-continual, 20% holdout) -> NB6 (continual B40-C10) -> NB7 (unused val, one extraction).
usage: python make_w2.py <backbone> <owner>"""
import json, os, re, sys
bk, own = sys.argv[1], sys.argv[2]; BOTH = len(sys.argv) > 3 and sys.argv[3] == "both"   # both: B40-C10 and B0-C10
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; S1, S2, S6 = f"{K}/nb1/src", f"{K}/nb2/src", f"{K}/nb6/src"
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read(); setbk = lambda c: re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', c, count=1, flags=re.M)
FEAT = f"{own}/mlcil-w1-extract-{bk}-448"; NB4 = f"mlcil-w2-nb4-{bk}"; NB6 = f"mlcil-w2-nb6-{bk}"; NB7 = f"mlcil-w2-nb7-{bk}"
PRED = (f"# PREDICTION (fixed before running): non-continual U4 vs (2) on the unused val, thresholds small >= +3, medium >= +2, all >= +2, large >= -0.5.\n"
        f"# Expected: DINOv3 ĐẠT; iBOT ĐẠT; DINOv2 of another size ĐẠT; DINO (v1) and SigLIP 2: no prediction. Backbone here: {bk}\n")
def write(sub, slug, cells, kernels, datasets):
    d = f"{H}/w2/{bk}/{sub}"; os.makedirs(d, exist_ok=True)
    json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5},
              open(f"{d}/{slug}.ipynb", "w"), indent=1)
    json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
               "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": datasets, "kernel_sources": kernels, "competition_sources": []},
              open(f"{d}/kernel-metadata.json", "w"), indent=1); print("built", d)
cfg4 = PRED + setbk(rd(f"{S2}/c0_config.py")) + '\nHOLDOUT_FRAC = 0.20\nPATCH_DIMS = [256]\nIMG_RES = 448\nRESULT_TAG = "nb4"\n'
write("nb4", NB4, [cfg4, rd(f"{S2}/c1_setup.py"), "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), "%%writefile worker_nb2.py\n" + rd(f"{S2}/c3_worker.py"), rd(f"{S2}/c4_union.py")], [FEAT], [])
prot = 'PROTOCOLS = {"B40-C10": [list(range(0, 40))] + [list(range(40 + 10 * i, 50 + 10 * i)) for i in range(4)]' + (', "B0-C10": [list(range(10 * i, 10 * i + 10)) for i in range(8)]' if BOTH else '') + '}\n'
cfg6 = PRED + setbk(rd(f"{S6}/c0_config.py")) + "\n" + prot
write("nb6", NB6, [cfg6, rd(f"{S2}/c1_setup.py"), "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), "%%writefile worker_cl.py\n" + rd(f"{S6}/c3_worker_cl.py"), rd(f"{S6}/c4_run_cl.py")],
      [FEAT, f"{own}/{NB4}"], [])
cfg7 = PRED + setbk(rd(f"{S1}/c0_config.py")) + ('\nIMG_SIZE = 448\nBATCH = 32\nPCA_DIM = 256\nN_VAL = 10000\nMETA_SPLITS = [("val2014", N_VAL, True)]\nRESULT_TAG = "nb7"\n' + prot)
write("nb7", NB7, [cfg7, rd(f"{S1}/c1_setup.py"), rd(f"{S1}/c2_meta.py"), "%%writefile worker_nb1.py\n" + rd(f"{S1}/c3_worker.py"), "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"),
                    rd(f"{S6}/c7_confirm_cl.py")], [FEAT, f"{own}/{NB4}", f"{own}/{NB6}"], ["jeffaudi/coco-2014-dataset-for-yolov3"])
