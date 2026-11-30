"""Continual supplement 'G-dedup' (no repeated counting in the global head) on stored features of one backbone.
usage: python make_dd.py <backbone> <owner> [job2]"""
import json, os, re, sys
bk, own = sys.argv[1], sys.argv[2]; JOB2 = len(sys.argv) > 3 and sys.argv[3] == "job2"
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; S2, S6 = f"{K}/nb2/src", f"{K}/nb6/src"
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read()
PRED = '''# PREDICTIONS (fixed before running; not changed after seeing results). DINOv2-B, B40-C10, unused val, final state:
#  D1: G-dedup equals G of reference A within 0.1 mAP in every object-size group (small, medium, large).
#  D2: U4-cl[G-dedup] equals U4 of reference A within 0.3 mAP (all).
#  D3: U4-cl[G-dedup] - G-dedup: medium >= +4, all >= +1.8, large >= -0.5.
#  Check (a): G-dedup weights after the last task equal reference A's G weights up to rounding error.
#  Other backbones / B0-C10 / JOB 2: report only, no threshold.
'''
slug = f"mlcil-dd-{bk}"
cfg = (PRED + re.sub(r'^BACKBONE = "\w+"', f'BACKBONE = "{bk}"', rd(f"{S6}/c0_config.py"), count=1, flags=re.M)
       + '\nPROTOCOLS = {"B40-C10": [list(range(0, 40))] + [list(range(40 + 10 * i, 50 + 10 * i)) for i in range(4)], "B0-C10": [list(range(10 * i, 10 * i + 10)) for i in range(8)]}\n'
       + f'FEATS_HINT = "w1-extract-{bk}-448"\nRESULT_TAG = "dd"\nRUN_JOB2 = {JOB2}\n')
cells = [cfg, rd(f"{S2}/c1_setup.py"), "%%writefile lib_nb2.py\n" + rd(f"{S2}/c2_lib.py"), "%%writefile worker_cl.py\n" + rd(f"{S6}/c3_worker_cl.py"), rd(f"{S6}/c10_dedup.py")]
d = f"{H}/dd/{bk}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"), indent=1)
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
           "kernel_sources": [f"{own}/mlcil-w1-extract-{bk}-448", f"{own}/mlcil-w2-nb4-{bk}", f"{own}/mlcil-w2-nb6-{bk}", f"{own}/mlcil-w2-nb7-{bk}"]}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", d)
