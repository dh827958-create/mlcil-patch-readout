"""RUN 12 add-on notebooks (S with the incremental G / L of RUN 12): make_r10.py kind "r12" with the add-on script and worker, the RUN 12 output as an
extra input, slug mlcil-run12s-<backbone>, written to kaggle/run12/run/. usage: python make_r12s.py <backbone> <owner> [lists]"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); src = open(f"{H}/../run10/make_r10.py").read()
def rep(a, b):
    global src; assert src.count(a) == 1, a; src = src.replace(a, b)
rep('"%%writefile r12_worker.py\\n" + rd(f"{H}/r12_worker.py"), rd(f"{H}/r12.py")]', '"%%writefile r12s_worker.py\\n" + rd(f"{H}/../run12/r12s_worker.py"), rd(f"{H}/../run12/r12s.py")]')
rep('f"{own}/mlcil-run10-l18-{bk}"] if kind in ("r11", "r12", "s", "g")', 'f"{own}/mlcil-run10-l18-{bk}", f"{own}/mlcil-run12-{bk}"] if kind in ("r11", "r12", "s", "g")')
rep('f"mlcil-run12-{bk}" if kind == "r12"', 'f"mlcil-run12s-{bk}" if kind == "r12"')
rep('d = f"{H}/run/{slug}"', 'd = f"{H}/../run12/run/{slug}"')
rep('PRED = """', 'PRED = """# RUN 12 add-on (S with the incremental G / L): only prediction: S dedup - S joint within +-0.05 mAP (all), both backbones and protocols.\n')
sys.argv = [f"{H}/../run10/make_r10.py", "r12"] + sys.argv[1:]; __file__ = f"{H}/../run10/make_r10.py"
exec(compile(src, __file__, "exec"))
