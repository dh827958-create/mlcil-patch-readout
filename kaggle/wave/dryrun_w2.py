"""CPU dry run of the wave-2 chain (NB1 synthetic -> NB4 -> NB6 B40 -> NB7) using the generated notebooks of one backbone."""
import json, os, sys, subprocess
H = os.path.dirname(os.path.abspath(__file__)); K = f"{H}/.."; root = os.path.abspath(sys.argv[1]); bk = sys.argv[2]; os.makedirs(root, exist_ok=True)
d1 = open(f"{K}/nb1/tools/dryrun_nb1.py").read().replace("N_VAL = None", "N_VAL = 15").replace("H = os.path.dirname(os.path.abspath(__file__))", f"H = {K + '/nb1/tools'!r}")
d1 = d1.replace('("train2014", 60), ("val2014", 30)', '("train2014", 160), ("val2014", 40)').replace("N_TRAIN = 40", "N_TRAIN = None")
open(f"{root}/d1.py", "w").write(d1); assert subprocess.run([sys.executable, f"{root}/d1.py", f"{root}/s1", bk]).returncode == 0
def run_nb(nb, extra, env, work):
    os.makedirs(work, exist_ok=True); code = ""
    for i, c in enumerate(json.load(open(nb))["cells"]):
        src = "".join(c["source"])
        if src.startswith("%%writefile"): fn, body = src.split("\n", 1); code += f"open({os.path.join(work, fn.split()[1])!r}, 'w').write({body!r})\n"
        else: code += src + "\n" + (extra + "\n" if i == 0 else "")
    open(f"{work}/_main.py", "w").write(code); return subprocess.run([sys.executable, f"{work}/_main.py"], env=dict(os.environ, **env), cwd=work).returncode
def links(d, m):
    os.makedirs(d, exist_ok=True)
    for n, s in m.items():
        if not os.path.exists(f"{d}/{n}"): os.symlink(s, f"{d}/{n}")
W = f"{H}/w2/{bk}"; nbs = {n: [f for f in os.listdir(f"{W}/{n}") if f.endswith(".ipynb")][0] for n in ["nb4", "nb6", "nb7"]}
links(f"{root}/i4", {"nb1": f"{root}/s1/work_{bk}"})
assert run_nb(f"{W}/nb4/{nbs['nb4']}", "RP_DIMS = [64, 256]\nPATCH_DIMS = [8]", {"NB2_DRYRUN": "1", "NB2_WORK": f"{root}/w4", "NB2_INPUT": f"{root}/i4"}, f"{root}/w4") == 0, "NB4"
links(f"{root}/i6", {"nb1": f"{root}/s1/work_{bk}", "nb4": f"{root}/w4"})
assert run_nb(f"{W}/nb6/{nbs['nb6']}", "", {"NB2_DRYRUN": "1", "NB2_WORK": f"{root}/w6", "NB2_INPUT": f"{root}/i6"}, f"{root}/w6") == 0, "NB6"
links(f"{root}/i7", {"ds": f"{root}/s1/input/ds", "nb1": f"{root}/s1/work_{bk}", "nb4": f"{root}/w4", "nb6": f"{root}/w6"})
assert run_nb(f"{W}/nb7/{nbs['nb7']}", "IMG_SIZE = 224\nBATCH = 8\nPCA_DIM = 8\nN_VAL = 15\nMETA_SPLITS = [('val2014', N_VAL, True)]",
              {"NB1_DRYRUN": "1", "NB1_WORK": f"{root}/w7", "NB1_INPUT": f"{root}/i7"}, f"{root}/w7") == 0, "NB7"
R = json.load(open(f"{root}/w7/results_nb7_{bk}.json")); print("W2 CHAIN OK", R["status"], R.get("P_nonCL_U4_vs_2", {}).get("pass"))
