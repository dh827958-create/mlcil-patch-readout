"""CPU dry run of NB6 on synthetic features (signal planted in patches), executing the generated notebook."""
import json, os, sys, subprocess, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); root = os.path.abspath(sys.argv[1]); bk = "dino"
F = f"{root}/input/nb1/feats_{bk}"; FZ = f"{root}/input/nb4/frozen_{bk}"; work = f"{root}/work"
for d in [F, FZ, work]: os.makedirs(d, exist_ok=True)
rs = np.random.RandomState(0); C, D, NP, Dp = 80, 24, 16, 16; A = rs.randn(C, Dp); BC = rs.randn(Dp, D)
def make(n, sp):
    Y = (rs.rand(n, C) < 0.05).astype(np.uint8); Y[np.arange(n), rs.randint(0, C, n)] = 1
    patch = rs.randn(n, NP, Dp) * 0.5
    for i in range(n):
        for j, c in enumerate(np.where(Y[i])[0]): patch[i, j % NP] += A[c]
    cls = patch.mean(1) @ BC * 0.3 + rs.randn(n, D)
    np.save(f"{F}/{sp}_cls.npy", cls.astype(np.float16)); np.save(f"{F}/{sp}_meanpatch.npy", np.tile(patch.mean(1), (1, 2))[:, :D].astype(np.float16))
    np.save(f"{F}/{sp}_patch_pca.npy", patch.astype(np.float16))
    area = np.where(Y > 0, rs.choice([500, 3000, 20000], size=Y.shape), 0).astype(np.float32)
    return {f"{sp}_labels": Y, f"{sp}_maxarea": area, f"{sp}_nobj": (Y.sum(1) + rs.randint(0, 3, n)).astype(np.int16),
            f"{sp}_largest_cls": np.array([np.where(y)[0][np.argmax(a[np.where(y)[0]])] for y, a in zip(Y, area)], np.int16)}
np.savez(f"{F}/meta.npz", **make(800, "train"), **make(300, "val"))
json.dump({"params": {str(s): {"L_k": [3, 1, 1][s], "L_eps": 1e-7, "G_lam": [1e-3, 1e-3, 1e-4][s]} for s in range(3)}}, open(f"{FZ}/frozen.json", "w"))
nb = json.load(open(f"{H}/../run_{bk}/mlcil-nb6-continual-{bk}-448.ipynb")); code = ""
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    if src.startswith("%%writefile"): fn, body = src.split("\n", 1); code += f"open({os.path.join(work, fn.split()[1])!r}, 'w').write({body!r})\n"
    else: code += src + "\n"
open(f"{work}/_main.py", "w").write(code)
r = subprocess.run([sys.executable, f"{work}/_main.py"], env=dict(os.environ, NB2_DRYRUN="1", NB2_WORK=work, NB2_INPUT=f"{root}/input"), cwd=work)
R = json.load(open(f"{work}/results_nb6_{bk}.json")); print("STATUS", R.get("status"), R.get("order_invariance_L_rel_err"), R.get("P1")); sys.exit(r.returncode)
