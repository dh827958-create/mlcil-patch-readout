"""CPU dry run of NB1 with synthetic COCO + tiny random ViTs, 2 simulated GPUs (2 CPU workers).
usage: python dryrun_nb1.py <scratch dir> [backbone]"""
import json, os, sys, random, subprocess, numpy as np
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); SRC = f"{H}/../src"
root = os.path.abspath(sys.argv[1]); bk = sys.argv[2] if len(sys.argv) > 2 else "dino"
inp, work = f"{root}/input/ds/coco2014", f"{root}/work_{bk}"
os.makedirs(work, exist_ok=True); rng = random.Random(0)
cats = [{"id": i * 3 + 1, "name": f"c{(79 - i):02d}"} for i in range(80)]   # id order != alphabetical order
for split, n in [("train2014", 60), ("val2014", 30)]:
    os.makedirs(f"{inp}/images/{split}", exist_ok=True); os.makedirs(f"{inp}/labels/{split}", exist_ok=True)
    imgs, anns = [], []
    for k in range(n):
        fn = f"COCO_{split}_{k:012d}.jpg"; w, h = rng.randint(200, 640), rng.randint(200, 640)
        imgs.append({"id": k + 1, "file_name": fn, "width": w, "height": h})
        if not (split == "val2014" and k == 0):        # one file missing on disk
            arr = np.random.RandomState(k).randint(0, 255, (h, w, 3), np.uint8)
            im = Image.fromarray(arr)
            if k == 1: im = im.convert("L")
            if k == 2: im = im.convert("CMYK")
            im.save(f"{inp}/images/{split}/{fn}", "JPEG")
        if k == 3: continue                             # image with no annotation
        for _ in range(rng.randint(1, 6)):
            c = rng.choice(cats); a = float(rng.randint(10, 20000))
            anns.append({"id": len(anns) + 1, "image_id": k + 1, "category_id": c["id"], "area": a,
                         "iscrowd": int(k == 4), "bbox": [1, 2, 3, 4]})   # k==4: crowd only -> no label
    os.makedirs(f"{inp}/annotations", exist_ok=True)
    json.dump({"images": imgs, "annotations": anns, "categories": cats}, open(f"{inp}/annotations/instances_{split}.json", "w"))
cfg = open(f"{SRC}/c0_config.py").read()
cfg += f'\nBACKBONE = "{bk}"\nN_TRAIN = 40\nN_VAL = None\nPCA_DIM = 8\nPCA_FIT_IMGS = 16\nBATCH = 8\n'
code = cfg + "\n" + open(f"{SRC}/c1_setup.py").read() + "\n" + open(f"{SRC}/c2_meta.py").read() + "\n"
code += f"open({work + '/worker_nb1.py'!r}, 'w').write({open(f'{SRC}/c3_worker.py').read()!r})\n" + open(f"{SRC}/c4_run.py").read()
open(f"{work}/_dry_main.py", "w").write(code)
env = dict(os.environ, NB1_DRYRUN="1", NB1_WORK=work, NB1_INPUT=f"{root}/input")
r = subprocess.run([sys.executable, f"{work}/_dry_main.py"], env=env)
R = json.load(open(f"{work}/results_nb1_{bk}.json")); print("STATUS", R["status"], R["data"]["val"])
sys.exit(r.returncode or (R["status"] != "OK"))
