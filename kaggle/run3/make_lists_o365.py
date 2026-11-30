"""RUN 3 split lists for Objects365 v2 val (created ONCE, committed, embedded in both notebooks; checksum printed).
usage: python make_lists_o365.py zhiyuan_objv2_val.json out.npz
Eligible image: >= 1 non-crowd box. Random by image id (sorted ids, RandomState(0)): 20,000 learning + 10,000 evaluation, disjoint.
Fixed holdout: 20% of the learning images (sorted learning ids, RandomState(0)). Class index = category id order of the json (sorted by id).
Size of an (image, class) pair = area of the class's LARGEST box / image area (boxes, not masks)."""
import sys, json, hashlib, numpy as np
src, out = sys.argv[1:3]
J = json.load(open(src)); cats = sorted(J["categories"], key=lambda c: c["id"]); cid = {c["id"]: i for i, c in enumerate(cats)}; C = len(cats)
ims = {im["id"]: im for im in J["images"]}; boxes = {}
for a in J["annotations"]:
    if a.get("iscrowd", 0): continue
    boxes.setdefault(a["image_id"], []).append((cid[a["category_id"]], float(a["bbox"][2]) * float(a["bbox"][3])))
elig = np.array(sorted(boxes), np.int64); print("images", len(ims), "eligible (>=1 non-crowd box)", len(elig), "classes", C)
import os; NL, NE = int(os.environ.get("NL", 20000)), int(os.environ.get("NE", 10000))
p = np.random.RandomState(0).permutation(len(elig)); learn = np.sort(elig[p[:NL]]); ev = np.sort(elig[p[NL:NL + NE]])
hold = np.sort(learn[np.random.RandomState(0).permutation(len(learn))[:int(round(0.2 * len(learn)))]])
def meta(ids):
    n = len(ids); Y = np.zeros((n, C), bool); R = np.zeros((n, C), np.float32); big = np.full(n, -1, np.int16); nobj = np.zeros(n, np.int16)
    for r, i in enumerate(ids):
        im = ims[int(i)]; area = float(im["width"]) * float(im["height"]); best = -1
        for c, a in boxes[int(i)]:
            Y[r, c] = True; R[r, c] = max(R[r, c], a / area); nobj[r] += 1
            if a > best: best = a; big[r] = c
    return Y, R, big, nobj
O = {"learn_ids": learn, "eval_ids": ev, "hold_ids": hold, "class_names": np.array([c["name"] for c in cats]),
     "file_learn": np.array([ims[int(i)]["file_name"].split("/")[-1] for i in learn]), "file_eval": np.array([ims[int(i)]["file_name"].split("/")[-1] for i in ev])}
for k, ids in [("learn", learn), ("eval", ev)]:
    Y, R, big, nobj = meta(ids); O[f"{k}_labels_packed"] = np.packbits(Y, axis=1); r_, c_ = np.nonzero(Y); O[f"{k}_ratio_rc"] = np.stack([r_, c_]).astype(np.int32); O[f"{k}_ratio_v"] = R[r_, c_]
    O[f"{k}_largest"] = big; O[f"{k}_nobj"] = nobj
np.savez_compressed(out, **O); h = hashlib.sha256(open(out, "rb").read()).hexdigest()
slim = out.replace(".npz", "_ids.npz"); np.savez_compressed(slim, **{k: O[k] for k in ["learn_ids", "eval_ids", "hold_ids"]}); print("slim (ids only, embedded in the notebooks)", slim, hashlib.sha256(open(slim, "rb").read()).hexdigest())
for k in ["learn_ids", "eval_ids", "hold_ids"]: print(k, len(O[k]), hashlib.sha256(np.ascontiguousarray(O[k]).tobytes()).hexdigest())
print("file sha256", h)
