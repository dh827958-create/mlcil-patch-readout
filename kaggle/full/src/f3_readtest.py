# Early read test of the merge (CPU, section "Thử job gộp sớm"): attach the parts finished so far and read everything the merge reads.
import os, sys, json, glob, hashlib, numpy as np
INPUT = os.environ.get("NB2_INPUT", "/kaggle/input"); found = {}
for f in glob.glob(f"{INPUT}/**/inventory.json", recursive=True):
    inv = json.load(open(f))
    if inv["mode"] == MODE and inv["backbone"] == BACKBONE: found[inv["part"]] = (os.path.dirname(f), inv)
print("parts found:", sorted(found)); assert found, "no part found"
for p, (d, inv) in sorted(found.items()):
    assert inv["lists_sha256"] == LISTS_SHA256, p
    for sp in ["train", "val", "testc"]:
        ids = np.load(f"{d}/ids_{sp}.npy"); assert hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest() == inv[f"ids_{sp}_sha256"] and ((ids % inv["nparts"]) == p).all()
    z = np.load(f"{d}/blocks.npz"); bad = [k for k in z.files if not np.isfinite(z[k]).all()]
    assert len(z.files) == 10 * len(inv["block_names"]) and not bad, (p, len(z.files), bad[:3])
    for k in ["cls_train", "mp_train", "ps_train", "patch_train", "cls_val", "patch_val"]:
        a = np.load(f"{d}/{k}.npy", mmap_mode="r"); x = np.asarray(a[:64], np.float32); assert np.isfinite(x).all(), (p, k)
    print(f"part {p}: OK", {k: inv[k] for k in inv if k.startswith("n_")}, "blocks", len(inv["block_names"]), "bytes", inv["bytes"])
print("READTEST OK")
