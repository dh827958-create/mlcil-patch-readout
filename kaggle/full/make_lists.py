"""Shared deterministic lists for the full-COCO run (created ONCE, committed, embedded in every notebook; checksum printed).
usage: python make_lists.py instances_train2014.json subset_meta.npz nb7_meta.npz out.npz
Class index = alphabetical category name (as NB1). Labels: non-crowd annotations only (as NB1); eligible = >= 1 non-crowd annotation."""
import sys, json, hashlib, numpy as np
ann, msub, mnb7, out = sys.argv[1:5]
J = json.load(open(ann)); cats = sorted(J["categories"], key=lambda c: c["name"]); cid = {c["id"]: i for i, c in enumerate(cats)}; C = len(cats)
ids = np.array(sorted(im["id"] for im in J["images"]), np.int64); row = {int(i): r for r, i in enumerate(ids)}
Y = np.zeros((len(ids), C), np.uint8)
for a in J["annotations"]:
    if not a["iscrowd"]: Y[row[a["image_id"]], cid[a["category_id"]]] = 1
elig = Y.any(1); tr_ids = ids[elig]; Ytr = Y[elig]; print("train2014 images", len(ids), "eligible", len(tr_ids))
S = np.load(msub); sub = S["train_image_id"].astype(np.int64); import os; NTC = int(os.environ.get("NTC", 10000)); assert np.isin(sub, tr_ids).all() and len(np.unique(sub)) == len(sub)
assert (np.sort(sub) == sub).all(), "subset rows are sorted by image id"
rest = tr_ids[~np.isin(tr_ids, sub)]
tc = np.sort(rest[np.random.RandomState(0).permutation(len(rest))[:NTC]])                      # test-C, seed 0, disjoint from the 20k subset
full = tr_ids[~np.isin(tr_ids, tc)]                                                                # train = remaining eligible train2014
nh = int(round(0.2 * len(full))); hold = np.sort(full[np.random.RandomState(0).permutation(len(full))[:nh]])   # fixed per-image holdout
PROT = {"B40-C10": [list(range(0, 40))] + [list(range(40 + 10 * i, 50 + 10 * i)) for i in range(4)], "B0-C10": [list(range(10 * i, 10 * i + 10)) for i in range(8)]}
lab = {int(i): r for r, i in enumerate(tr_ids)}
def first_task(id_arr, prot):
    L = Ytr[[lab[int(i)] for i in id_arr]]; f = np.full(len(id_arr), -1, np.int8)
    for t, cls in enumerate(PROT[prot]): f[(f < 0) & L[:, cls].any(1)] = t
    return f
O = {"train_ids": tr_ids, "train_labels_packed": np.packbits(Ytr, axis=1), "class_names": np.array([c["name"] for c in cats]),
     "testC_ids": tc, "full_train_ids": full, "full_hold_ids": hold, "subset_ids": sub,
     "val_old_ids": S["val_image_id"].astype(np.int64), "val_unused_ids": np.load(mnb7)["val_image_id"].astype(np.int64)}
for p in PROT: O[f"full_first_{p}"] = first_task(full, p); O[f"sub_first_{p}"] = first_task(sub, p)
# gate (a): the ORIGINAL NB4 / NB6 splits on the 20k subset, seed 0 (rows = subset order = sorted ids)
N = len(sub); p4 = np.random.RandomState(1000).permutation(N); O["gate_nb4_hold_ids"] = np.sort(sub[p4[:int(round(0.2 * N))]])
Ls = Ytr[[lab[int(i)] for i in sub]]
for p, tasks in PROT.items():
    rs = np.random.RandomState(5000); H = []
    for t, cls in enumerate(tasks):
        tidx = np.where(Ls[:, cls].any(1))[0]; nh_ = int(round(0.2 * len(tidx))); perm = rs.permutation(len(tidx)); H.append(np.sort(sub[tidx[perm[:nh_]]]))
    O[f"gate_nb6_hold_{p}"] = np.concatenate(H); O[f"gate_nb6_hold_{p}_len"] = np.array([len(h) for h in H])
# gate (b): the NEW fixed per-image holdout rule applied to the subset (20%, seed 0, by image id)
O["gate_new_hold_ids"] = np.sort(sub[np.random.RandomState(0).permutation(N)[:int(round(0.2 * N))]])
assert len(np.intersect1d(tc, sub)) == 0 and len(np.intersect1d(O["val_old_ids"], O["val_unused_ids"])) == 0
np.savez_compressed(out, **O)
h = hashlib.sha256(open(out, "rb").read()).hexdigest()
print({k: (v.shape, v.dtype.name) for k, v in O.items()}); print("train eligible", len(tr_ids), "test-C", len(tc), "train", len(full), "hold", len(hold),
      "val old", len(O["val_old_ids"]), "val unused", len(O["val_unused_ids"])); print("sha256", h)
