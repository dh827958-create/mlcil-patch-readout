"""CPU dry run of NB2 on synthetic features with planted signal, 2 CPU workers. usage: python dryrun_nb2.py <scratch> [backbone]"""
import json, os, sys, subprocess, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); SRC = f"{H}/../src"
root = os.path.abspath(sys.argv[1]); bk = sys.argv[2] if len(sys.argv) > 2 else "dino"
F = f"{root}/input/nb1/feats_{bk}"; work = f"{root}/work_{bk}"; os.makedirs(F, exist_ok=True); os.makedirs(work, exist_ok=True)
rs = np.random.RandomState(0); C, D, NP, Dp = 80, 32, 16, 16
A = rs.randn(C, Dp); BC = rs.randn(Dp, D)   # class prototypes / CLS map shared by train and val
def make(n, sp):
    Y = (rs.rand(n, C) < 0.05).astype(np.uint8); Y[np.arange(n), rs.randint(0, C, n)] = 1
    patch = rs.randn(n, NP, Dp) * 0.5
    for i in range(n):
        for j, c in enumerate(np.where(Y[i])[0]): patch[i, j % NP] += A[c]   # each class lives in one patch
    cls = patch.mean(1) @ BC * 0.3 + rs.randn(n, D)
    np.save(f"{F}/{sp}_cls.npy", cls.astype(np.float16)); np.save(f"{F}/{sp}_meanpatch.npy", np.tile(patch.mean(1), (1, 2)).astype(np.float16))
    np.save(f"{F}/{sp}_patch_pca.npy", patch.astype(np.float16))
    area = np.where(Y > 0, rs.choice([500, 3000, 20000], size=Y.shape), 0).astype(np.float32)
    nobj = Y.sum(1) + rs.randint(0, 3, n)
    return {f"{sp}_labels": Y, f"{sp}_maxarea": area, f"{sp}_nobj": nobj.astype(np.int16),
            f"{sp}_largest_cls": np.array([np.where(y)[0][np.argmax(a[np.where(y)[0]])] for y, a in zip(Y, area)], np.int16),
            f"{sp}_ndistinct": Y.sum(1).astype(np.int16)}
meta = {**make(600, "train"), **make(300, "val")}
np.savez(f"{F}/meta.npz", **meta)
cfg = open(f"{SRC}/c0_config.py").read() + f'\nBACKBONE = "{bk}"\nRP_DIMS = [64, 256]\nHOLDOUT_FRAC = 0.2\nPATCH_DIMS = [16]\nIMG_RES = 448\nRESULT_TAG = "nb4"\n'
code = cfg + "\n" + open(f"{SRC}/c1_setup.py").read() + "\n"
for fn, src in [("lib_nb2.py", "c2_lib.py"), ("worker_nb2.py", "c3_worker.py")]:
    code += f"open({fn!r}, 'w').write({open(f'{SRC}/{src}').read()!r})\n"
code += open(f"{SRC}/c4_union.py").read()
open(f"{work}/_dry_main.py", "w").write(code)
env = dict(os.environ, NB2_DRYRUN="1", NB2_WORK=work, NB2_INPUT=f"{root}/input")
r = subprocess.run([sys.executable, f"{work}/_dry_main.py"], env=env, cwd=work)
R = json.load(open(f"{work}/results_nb4_{bk}.json")); print("STATUS", R.get("status"), R["checks"])
sys.exit(r.returncode or R.get("status") != "OK")
