"""Build the full-COCO notebooks. usage: python make_full.py <backbone> <owner> <gate|full> [lists.npz]
DINOv2-B: 8 parts (2 per notebook, 4 notebooks); DINOv3-B: 4 parts (2 notebooks). One merge notebook per backbone and mode."""
import json, os, sys, base64, hashlib, subprocess
bk, own, mode = sys.argv[1:4]; LF = sys.argv[4] if len(sys.argv) > 4 else None
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; R = f"{K}/.."
LF = LF or f"{R}/data/full_coco_lists.npz"; LB = open(LF, "rb").read(); SHA = hashlib.sha256(LB).hexdigest(); B64 = base64.b64encode(LB).decode()
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
SPEC = {"dino": ("vit_base_patch14_reg4_dinov2.lvd142m", 14, False, 8), "dinov3b": ("vit_base_patch16_dinov3.lvd1689m", 16, True, 4)}
MODEL, PATCH, FP32, NPARTS = SPEC[bk]
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
rd = lambda p: open(p).read()
PRED = """# PREDICTIONS (fixed before running; thresholds not changed after seeing results). On test-C, both backbones:
#  non-continual U4 - (2): medium >= +3.5; not-largest >= +2.5; all >= +1.5; large >= -0.5; small: report only.
#  continual, after the last task, B40-C10 and B0-C10:
#   D1 G-dedup = G of reference A within 0.1 mAP in every group.   D2 U4-cl[G-dedup] = U4 of reference A within 0.3 mAP (all), report only.
#   D3 U4-cl[G-dedup, L-dedup] - G-dedup: medium >= +3.5; all >= +1.5; large >= -0.5.   D4 U4-cl[G-dedup, L-dedup] = U4 of A within 0.3 mAP (all).
#  gate (b): new fixed per-image holdout vs original NB6 rule, |diff| < 0.3 mAP (all) for G-naive, L-cl, U4-cl[G-naive].
"""
def write(slug, cells, kernels, datasets):
    d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
    json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
    json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
               "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": datasets, "kernel_sources": kernels, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d)
def write_cpu(slug, cells, kernels):
    d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
    json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
    json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
               "enable_internet": False, "dataset_sources": [], "kernel_sources": kernels, "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("built", d)
common = f'LISTS_SHA256 = "{SHA}"\nLISTS_B64 = "{B64}"\n'
FEAT = f"{own}/mlcil-w1-extract-{bk}-448"; parts_slugs = []
for a in range(0, NPARTS, 2):
    slug = f"mlcil-full-{mode}-{bk}-p{a}{a + 1}"; parts_slugs.append(slug)
    cfg = PRED + f'BACKBONE = "{bk}"\nMODEL = "{MODEL}"\nPATCH = {PATCH}\nFP32 = {FP32}\nMODE = "{mode}"\nNPARTS = {NPARTS}\nPARTS = [{a}, {a + 1}]\nIMG_SIZE = 448\nBATCH = 32\nFEATS_HINT = "w1-extract-{bk}-448"\nCOMMIT = "{COMMIT}"\n' + common
    write(slug, [cfg, "%%writefile worker_nb1.py\n" + rd(f"{K}/nb1/src/c3_worker.py"), "%%writefile f0_common.py\n" + rd(f"{H}/src/f0_common.py"), rd(f"{H}/src/f1_part.py")],
          [FEAT], ["jeffaudi/coco-2014-dataset-for-yolov3"])
cfg = PRED + f'BACKBONE = "{bk}"\nMODE = "{mode}"\nNPARTS = {NPARTS}\nCOMMIT = "{COMMIT}"\n' + common
ks = [f"{own}/{s}" for s in parts_slugs] + ([f"{own}/mlcil-w2-nb4-{bk}", f"{own}/mlcil-w2-nb6-{bk}"] if mode == "gate" else [])
write(f"mlcil-full-{mode}-{bk}-merge", [cfg, "%%writefile lib_nb2.py\n" + rd(f"{K}/nb2/src/c2_lib.py"), "%%writefile f0_common.py\n" + rd(f"{H}/src/f0_common.py"), rd(f"{H}/src/f2_merge.py")],
      ks, ["jeffaudi/coco-2014-dataset-for-yolov3"])
if NPARTS == 8:   # early read test of the first lot (CPU notebook, does not use a GPU session)
    write_cpu(f"mlcil-full-{mode}-{bk}-readtest", [f'BACKBONE = "{bk}"\nMODE = "{mode}"\nLISTS_SHA256 = "{SHA}"\n' + rd(f"{H}/src/f3_readtest.py")], [f"{own}/{s}" for s in parts_slugs[:2]])
