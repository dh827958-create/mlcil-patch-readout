import os, glob, json, subprocess, sys, time, shutil
print("nproc", os.cpu_count()); print(shutil.disk_usage("/kaggle/working"))
print(subprocess.run("ls /kaggle/input; find /kaggle/input -maxdepth 5 -type d | head -40", shell=True, capture_output=True, text=True).stdout)
for split in ["train2014", "val2014"]:
    ds = [d for d in glob.glob(f"/kaggle/input/**/{split}", recursive=True) if os.path.isdir(d)]
    for d in ds:
        n = len(os.listdir(d)); print("IMGDIR", split, d, n, sorted(os.listdir(d))[:2])
    an = glob.glob(f"/kaggle/input/**/instances_{split}.json", recursive=True); print("ANN", split, an)
    if an:
        t = time.time(); J = json.load(open(an[0]))
        print(split, "images", len(J["images"]), "anns", len(J["annotations"]), "cats", len(J["categories"]), "load s", round(time.time()-t, 1))
        if split == "val2014": print([c["name"] for c in J["categories"]][:10], [c["id"] for c in J["categories"]][-5:])
        imgs_with = len({a["image_id"] for a in J["annotations"]}); print(split, "images with >=1 ann", imgs_with)
        print("file_name sample", J["images"][0]["file_name"])
import torch, torchvision; print("torch", torch.__version__, "tv", torchvision.__version__)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"])
import timm; print("timm", timm.__version__)
for name in ["vit_base_patch14_reg4_dinov2.lvd142m", "vit_base_patch16_224.augreg_in21k", "vit_base_patch16_224.mae"]:
    try:
        kw = {"img_size": 224} if "dinov2" in name else {}
        m = timm.create_model(name, pretrained=True, num_classes=0, **kw).eval()
        cfg = m.pretrained_cfg
        with torch.no_grad(): f = m.forward_features(torch.randn(1, 3, 224, 224))
        print("MODEL", name, "tokens", tuple(f.shape), "prefix", m.num_prefix_tokens, "mean", cfg.get("mean"), "std", cfg.get("std"), "interp", cfg.get("interpolation"), "crop", cfg.get("crop_pct"))
    except Exception as e: print("MODEL FAIL", name, repr(e))
print("DONE")
