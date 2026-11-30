# ---------- shared by part and merge notebooks: lists, protocols, image sets, blocks ----------
# ---------- shared lists (embedded; identical file in the repo: data/full_coco_lists.npz) ----------
LB = base64.b64decode(LISTS_B64); RES["lists_sha256"] = hashlib.sha256(LB).hexdigest(); print("LISTS sha256", RES["lists_sha256"])
assert RES["lists_sha256"] == LISTS_SHA256
L = dict(np.load(io.BytesIO(LB)))
PROT = {"B40-C10": [list(range(0, 40))] + [list(range(40 + 10 * i, 50 + 10 * i)) for i in range(4)], "B0-C10": [list(range(10 * i, 10 * i + 10)) for i in range(8)]}
Ylab = np.unpackbits(L["train_labels_packed"], axis=1)[:, :80]; lab_row = {int(i): r for r, i in enumerate(L["train_ids"])}
def find_imgdir(split):
    c = [d for d in sorted(glob.glob(f"{INPUT}/**/{split}", recursive=True)) if os.path.isdir(d)]
    c = [d for d in c if any(f.endswith(".jpg") for f in os.listdir(d)[:50])]; assert c, split; return c[0]
IMGDIR = {s: find_imgdir(s) for s in ["train2014", "val2014"]}
fname = lambda split, i: f"{IMGDIR[split]}/COCO_{split}_{int(i):012d}.jpg"
# ---------- image sets and blocks ----------
if MODE == "gate":
    TR = L["subset_ids"]; VAL = L["val_old_ids"]; TC = np.array([], np.int64); KEEP_TR = np.ones(len(TR), bool)
    first = {p: L[f"sub_first_{p}"] for p in PROT}; hold_new = np.isin(TR, L["gate_new_hold_ids"])
    BLK = {"nb4|hold": np.isin(TR, L["gate_nb4_hold_ids"])}; BLK["nb4|fit"] = ~BLK["nb4|hold"]
    for p, tasks in PROT.items():
        hl = np.split(L[f"gate_nb6_hold_{p}"], np.cumsum(L[f"gate_nb6_hold_{p}_len"])[:-1])
        for t, cls in enumerate(tasks):
            inT = Ylab[[lab_row[int(i)] for i in TR]][:, cls].any(1); h = np.isin(TR, hl[t]) & inT
            BLK[f"nb6|{p}|t{t}|hold"] = h; BLK[f"nb6|{p}|t{t}|fit"] = inT & ~h
else:
    TR = L["full_train_ids"]; VAL = np.concatenate([L["val_old_ids"], L["val_unused_ids"]]); TC = L["testC_ids"]
    first = {p: L[f"full_first_{p}"] for p in PROT}; hold_new = np.isin(TR, L["full_hold_ids"]); KEEP_TR = hold_new.copy(); BLK = {}
Ytr = Ylab[[lab_row[int(i)] for i in TR]]
BLK["one|hold"] = hold_new; BLK["one|nonhold"] = ~hold_new
for p, tasks in PROT.items():
    for t, cls in enumerate(tasks):
        rep = Ytr[:, cls].any(1); ded = first[p] == t
        for nm, m in [("rep", rep), ("ded", ded)]:
            BLK[f"{p}|t{t}|{nm}|hold"] = m & hold_new; BLK[f"{p}|t{t}|{nm}|nonhold"] = m & ~hold_new
BN = list(BLK); BMAT = np.stack([BLK[b] for b in BN], 1)
RES["sets"] = {"train": len(TR), "val": len(VAL), "testc": len(TC), "train_kept_patches": int(KEEP_TR.sum()), "blocks": len(BN)}; print(RES["sets"])
