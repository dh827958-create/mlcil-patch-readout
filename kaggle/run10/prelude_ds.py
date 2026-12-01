# Input tree for a run outside the account that holds the notebook outputs: the data come as ONE private dataset of flat files named
# "<dir>__<file>" (dataset uploads lose sub-directories); they are linked back into <dir>/<file> under /kaggle/working/_inp, next to the COCO dataset.
import os, glob
if os.environ.get("NB2_DRYRUN") != "1":
    _m = sorted(glob.glob("/kaggle/input/**/p0__inventory.json", recursive=True)); assert _m, "data dataset not found"; _root = os.path.dirname(_m[0]); _T = "/kaggle/working/_inp"
    for _f in glob.glob(f"{_root}/*__*"):
        _d, _n = os.path.basename(_f).split("__", 1); os.makedirs(f"{_T}/{_d}", exist_ok=True); os.path.lexists(f"{_T}/{_d}/{_n}") or os.symlink(_f, f"{_T}/{_d}/{_n}")
    for _c in glob.glob("/kaggle/input/*"):
        if _c != _root and not os.path.lexists(f"{_T}/{os.path.basename(_c)}"): os.symlink(_c, f"{_T}/{os.path.basename(_c)}")
    os.environ["NB2_INPUT"] = _T; print("input tree", sorted(os.listdir(_T)))
