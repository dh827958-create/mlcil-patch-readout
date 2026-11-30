# Labels + metadata. Class index = alphabetical by category name, as in KRT/L3A coco_loader (sorted names);
# NB3 uses the same order. Crowd annotations are dropped from labels (as in KRT/L3A) but kept in the raw table.
def build_split(split, n_take, seed, complement=False):
    J = json.load(open(ANN[split]))
    cats = sorted(J["categories"], key=lambda c: c["name"])
    names = [c["name"] for c in cats]; cid2idx = {c["id"]: i for i, c in enumerate(cats)}
    on_disk = set(os.listdir(IMGDIR[split]))
    anns = defaultdict(list)
    for a in J["annotations"]: anns[a["image_id"]].append(a)
    imgs = sorted(J["images"], key=lambda im: im["id"])
    missing = [im["file_name"] for im in imgs if im["file_name"] not in on_disk]
    present = [im for im in imgs if im["file_name"] in on_disk]
    nolabel = [im for im in present if not any(a["iscrowd"] == 0 for a in anns[im["id"]])]
    eligible = [im for im in present if any(a["iscrowd"] == 0 for a in anns[im["id"]])]
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(eligible))
    # complement=True: every eligible image NOT in the seed-0 subset of size n_take (unused val for confirmation)
    take = np.arange(len(eligible)) if n_take is None else np.sort(perm[n_take:] if complement else perm[:n_take])
    sel = [eligible[i] for i in take]
    N, C = len(sel), len(cats)
    labels = np.zeros((N, C), np.uint8); maxarea = np.zeros((N, C), np.float32)
    nobj = np.zeros(N, np.int16); ncrowd = np.zeros(N, np.int16); largest = np.full(N, -1, np.int16)
    wh = np.zeros((N, 2), np.int32); raw = []
    for r, im in enumerate(sel):
        wh[r] = im["width"], im["height"]; best = -1.0
        for a in anns[im["id"]]:
            c = cid2idx[a["category_id"]]
            raw.append((r, c, a["area"], a["iscrowd"], *a["bbox"]))
            if a["iscrowd"]: ncrowd[r] += 1; continue
            labels[r, c] = 1; nobj[r] += 1
            maxarea[r, c] = max(maxarea[r, c], a["area"])  # COCO 'area' = mask area in original pixels
            if a["area"] > best: best = a["area"]; largest[r] = c
    stats = {"json_images": len(imgs), "missing_on_disk": len(missing), "present": len(present),
             "no_label_removed": len(nolabel), "eligible": len(eligible), "selected": N,
             "missing_examples": missing[:5]}
    print(split, stats)
    return dict(files=np.array([f"{IMGDIR[split]}/{im['file_name']}" for im in sel]),
                image_id=np.array([im["id"] for im in sel], np.int64), wh=wh, labels=labels,
                maxarea=maxarea, nobj=nobj, ncrowd=ncrowd, largest_cls=largest,
                ndistinct=labels.sum(1).astype(np.int16),   # distinct classes per image (for other groupings)
                raw_ann=np.array(raw, np.float64).reshape(-1, 8)), names, [c["id"] for c in cats], stats

with guard("meta"):
    META = {}
    for split, n, comp in globals().get("META_SPLITS", [("train2014", N_TRAIN, False), ("val2014", N_VAL, False)]):
        d, names, coco_ids, st = build_split(split, n, SUBSET_SEED, comp)
        sp = split[:-4]; RES["data"][sp] = st
        for k, v in d.items(): META[f"{sp}_{k}"] = v
    META["class_names"] = np.array(names); META["coco_cat_ids"] = np.array(coco_ids)
    META["raw_ann_columns"] = np.array(["row", "cls", "area", "iscrowd", "x", "y", "w", "h"])
    np.savez(f"{OUT}/meta.npz", **META)
    RES["data"]["class_order"] = "alphabetical by name (KRT/L3A coco_loader)"
    for sp in ["train", "val"]:
        if f"{sp}_labels" in META: RES["data"][f"{sp}_pos_per_class_min"] = int(META[f"{sp}_labels"].sum(0).min())
    if RES["data"]["val"]["missing_on_disk"]:
        RES["notes"].append(f"val2014: {RES['data']['val']['missing_on_disk']} images listed in the annotation file are "
                            "missing from the Kaggle dataset; they are excluded (decision 1). Paper numbers need the full val set.")
assert "meta" not in FAILED, "metadata failed: stop"
