"""RUN 18 combination on Kaggle CPU (accelerator none). usage: python make_r18c.py <backbone> <owner> <dataset>"""
import json, os, sys, base64, hashlib, subprocess, lzma
bk, own, ds = sys.argv[1:4]; H = os.path.dirname(os.path.abspath(__file__)); R = f"{H}/../.."; rd = lambda p: open(p).read()
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); LB = open(f"{R}/data/full_coco_lists.npz", "rb").read()
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
cfg = (f'import base64, lzma, os, glob, sys, subprocess, hashlib\nBK = "{bk}"\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
       f'LB = lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}")); assert hashlib.sha256(LB).hexdigest() == LISTS_SHA256\n'
       'open("/kaggle/working/lists.npz", "wb").write(LB)\n')
run = ('g = lambda p: sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True))\n'
       'ann = g("instances_train2014.json")[0]; d18 = os.path.dirname(g(f"run18_9k_{BK}_hold.npz")[0]); r16 = g(f"run16_9k_{BK}_scores.npz")[0]; r16b = g(f"run16b_9k_{BK}_testc_scores.npz")[0]; print(ann, d18, r16, r16b, flush=True)\n'
       'r = subprocess.run([sys.executable, "/kaggle/working/r18_combine.py", BK, "/kaggle/working/lists.npz", ann, d18, r16, r16b, f"/kaggle/working/run18_combine_{BK}.json"], env=dict(os.environ, NT="4"), capture_output=True, text=True)\n'
       'print(r.stdout[-8000:], r.stderr[-6000:]); assert r.returncode == 0\n')
cells = [cfg, "%%writefile r18_combine.py\n" + rd(f"{H}/r18_combine.py"), run]
slug = f"mlcil-run18c-{bk}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
           "enable_internet": False, "dataset_sources": ["jeffaudi/coco-2014-dataset-for-yolov3", ds], "kernel_sources": [], "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", slug, os.path.getsize(f"{d}/{slug}.ipynb"))
