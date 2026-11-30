"""CPU dry run of the chain NB1 (synthetic COCO, tiny ViT) -> NB4 -> NB5, executing the GENERATED notebooks' cells.
usage: python dryrun_nb45.py <scratch> [backbone]"""
import json, os, sys, subprocess
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/../.."; root = os.path.abspath(sys.argv[1]); bk = sys.argv[2] if len(sys.argv) > 2 else "dino"
os.makedirs(root, exist_ok=True)
# 1) NB1 dry run with a 15-image val subset (so the complement is non-empty)
d1 = open(f"{K}/nb1/tools/dryrun_nb1.py").read().replace("N_VAL = None", "N_VAL = 15").replace("H = os.path.dirname(os.path.abspath(__file__))", f"H = {K + '/nb1/tools'!r}")
open(f"{root}/d1.py", "w").write(d1); assert subprocess.run([sys.executable, f"{root}/d1.py", f"{root}/s1", bk]).returncode == 0
def run_nb(nb, extra_cfg, env, work):
    os.makedirs(work, exist_ok=True); code = ""
    for i, c in enumerate(json.load(open(nb))["cells"]):
        src = "".join(c["source"])
        if src.startswith("%%writefile"):
            fn, body = src.split("\n", 1); fn = fn.split()[1]; code += f"open({os.path.join(work, fn)!r}, 'w').write({body!r})\n"
        else: code += src + "\n" + (extra_cfg + "\n" if i == 0 else "")
    open(f"{work}/_main.py", "w").write(code)
    return subprocess.run([sys.executable, f"{work}/_main.py"], env=dict(os.environ, **env), cwd=work).returncode
# 2) NB4 on the NB1 dry features
w4 = f"{root}/w4"
rc = run_nb(f"{K}/nb4/run_{bk}/mlcil-nb4-union-{bk}-448.ipynb", "RP_DIMS = [64, 256]\nPATCH_DIMS = [8]",
            {"NB2_DRYRUN": "1", "NB2_WORK": w4, "NB2_INPUT": f"{root}/s1/work_{bk}"}, w4); assert rc == 0, "NB4 failed"
# 3) NB5: inputs = synthetic COCO + NB1 output + NB4 output
inp = f"{root}/in5"; os.makedirs(inp, exist_ok=True)
for name, src in [("ds", f"{root}/s1/input/ds"), ("nb1", f"{root}/s1/work_{bk}"), ("nb4", w4)]:
    if not os.path.exists(f"{inp}/{name}"): os.symlink(src, f"{inp}/{name}")
w5 = f"{root}/w5"
rc = run_nb(f"{K}/nb5/run_{bk}/mlcil-nb5-confirm-{bk}-448.ipynb", "IMG_SIZE = 224\nBATCH = 8\nPCA_DIM = 8\nN_VAL = 15\nMETA_SPLITS = [('val2014', N_VAL, True)]",
            {"NB1_DRYRUN": "1", "NB1_WORK": w5, "NB1_INPUT": inp}, w5); assert rc == 0, "NB5 failed"
R = json.load(open(f"{w5}/results_nb5_{bk}.json")); print("NB5 STATUS", R["status"], R["checks"]["unused_val"])
