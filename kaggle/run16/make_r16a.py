"""RUN 16 A on Kaggle CPU: one notebook per setting (accelerator none). usage: python make_r16a.py <level> <backbone> <first branch> <owner>"""
import json, os, sys, base64, hashlib, subprocess, lzma
lv, bk, fb, own = sys.argv[1:5]; H = os.path.dirname(os.path.abspath(__file__)); R = f"{H}/../.."; rd = lambda p: open(p).read()
COMMIT = subprocess.run(["git", "-C", R, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); LB = open(f"{R}/data/full_coco_lists.npz", "rb").read()
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
key = f"{lv}|{bk}|{fb}"; tag = f"{lv}-{bk}-{fb.lower().replace('-', '')}"
cfg = (f'import base64, lzma, os, glob, sys, subprocess, hashlib\nKEY = "{key}"\nCOMMIT = "{COMMIT}"\nLISTS_SHA256 = "{hashlib.sha256(LB).hexdigest()}"\n'
       f'LB = lzma.decompress(base64.b64decode("{base64.b64encode(lzma.compress(LB, preset=9 | lzma.PRESET_EXTREME)).decode()}")); assert hashlib.sha256(LB).hexdigest() == LISTS_SHA256\n'
       f'W = "/kaggle/working/r"; os.makedirs(f"{{W}}/data", exist_ok=True); open(f"{{W}}/data/full_coco_lists.npz", "wb").write(LB)\n'
       f'd = f"{{W}}/kaggle/run16/out/mlcil-run16h-{bk}"; os.makedirs(d, exist_ok=True); os.makedirs(f"{{W}}/kaggle/analysis", exist_ok=True)\n'
       f'src = sorted(glob.glob("/kaggle/input/**/run16_{lv}_{bk}_scores.npz", recursive=True))[0]; os.path.lexists(f"{{d}}/run16_{lv}_{bk}_scores.npz") or os.symlink(src, f"{{d}}/run16_{lv}_{bk}_scores.npz"); print("scores", src)\n')
run = ('r = subprocess.run([sys.executable, "/kaggle/working/r16a_gate.py", W, f"/kaggle/working/run16a_{KEY.replace(chr(124), chr(95))}.json", KEY], env=dict(os.environ, NT="4"), capture_output=True, text=True); print(r.stdout[-5000:], r.stderr[-5000:]); assert r.returncode == 0\n'
       'import resource; print("cpu_max_rss_GB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6)\n')
cells = [cfg, "%%writefile r16a_gate.py\n" + rd(f"{H}/r16a_gate.py"), run]
slug = f"mlcil-run16a-{tag}"; d = f"{H}/run/{slug}"; os.makedirs(d, exist_ok=True)
json.dump({"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(f"{d}/{slug}.ipynb", "w"))
json.dump({"id": f"{own}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False,
           "enable_internet": False, "dataset_sources": [], "kernel_sources": [f"{own}/mlcil-run16h-{bk}"], "competition_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("built", slug, os.path.getsize(f"{d}/{slug}.ipynb"))
