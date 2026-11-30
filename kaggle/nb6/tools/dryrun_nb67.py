"""CPU dry run of NB1 (synthetic COCO, tiny ViT) -> NB6 (continual) -> NB7 (unused val), executing the GENERATED notebooks."""
import json, os, sys, subprocess
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/../.."; root = os.path.abspath(sys.argv[1]); bk = "dino"; os.makedirs(root, exist_ok=True)
d1 = open(f"{K}/nb1/tools/dryrun_nb1.py").read().replace("N_VAL = None", "N_VAL = 15").replace("H = os.path.dirname(os.path.abspath(__file__))", f"H = {K + '/nb1/tools'!r}")
d1 = d1.replace('("train2014", 60), ("val2014", 30)', '("train2014", 160), ("val2014", 40)').replace("N_TRAIN = 40", "N_TRAIN = None")
open(f"{root}/d1.py", "w").write(d1); assert subprocess.run([sys.executable, f"{root}/d1.py", f"{root}/s1", bk]).returncode == 0
os.makedirs(f"{root}/nb4/frozen_{bk}", exist_ok=True)
json.dump({"params": {str(s): {"L_k": [3, 1, 1][s], "L_eps": 1e-7, "G_lam": [1e-3, 1e-3, 1e-4][s]} for s in range(3)}}, open(f"{root}/nb4/frozen_{bk}/frozen.json", "w"))
def run_nb(nb, extra, env, work):
    os.makedirs(work, exist_ok=True); code = ""
    for i, c in enumerate(json.load(open(nb))["cells"]):
        src = "".join(c["source"])
        if src.startswith("%%writefile"): fn, body = src.split("\n", 1); code += f"open({os.path.join(work, fn.split()[1])!r}, 'w').write({body!r})\n"
        else: code += src + "\n" + (extra + "\n" if i == 0 else "")
    open(f"{work}/_main.py", "w").write(code); return subprocess.run([sys.executable, f"{work}/_main.py"], env=dict(os.environ, **env), cwd=work).returncode
inp6 = f"{root}/in6"; os.makedirs(inp6, exist_ok=True)
for n, s in [("nb1", f"{root}/s1/work_{bk}"), ("nb4", f"{root}/nb4")]:
    if not os.path.exists(f"{inp6}/{n}"): os.symlink(s, f"{inp6}/{n}")
w6 = f"{root}/w6"; assert run_nb(f"{K}/nb6/run_{bk}/mlcil-nb6-continual-{bk}-448.ipynb", "", {"NB2_DRYRUN": "1", "NB2_WORK": w6, "NB2_INPUT": inp6}, w6) == 0, "NB6 failed"
inp7 = f"{root}/in7"; os.makedirs(inp7, exist_ok=True)
for n, s in [("ds", f"{root}/s1/input/ds"), ("nb1", f"{root}/s1/work_{bk}"), ("nb6", w6)]:
    if not os.path.exists(f"{inp7}/{n}"): os.symlink(s, f"{inp7}/{n}")
w7 = f"{root}/w7"
assert run_nb(f"{K}/nb6/run7_{bk}/mlcil-nb7-cl-confirm-{bk}-448.ipynb", "IMG_SIZE = 224\nBATCH = 8\nPCA_DIM = 8\nN_VAL = 15\nMETA_SPLITS = [('val2014', N_VAL, True)]",
              {"NB1_DRYRUN": "1", "NB1_WORK": w7, "NB1_INPUT": inp7}, w7) == 0, "NB7 failed"
R = json.load(open(f"{w7}/results_nb7_{bk}.json")); print("NB7 STATUS", R["status"], R["checks"]["unused_val"], "P2:", {k: v["pass"] for k, v in R["P2"].items()})
