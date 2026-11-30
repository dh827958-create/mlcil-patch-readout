import os, glob, json, subprocess, sys, time, urllib.request
def sh(c): print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout[-3000:])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "timm"], check=False)
import torch, timm; print("torch", torch.__version__, "timm", timm.__version__)
print("== datasets"); sh("ls /kaggle/input/datasets/*/ 2>/dev/null; find /kaggle/input -maxdepth 6 -type d | grep -iv 'images/train2014\\|images/val2014' | head -60")
for pat in ["**/*voc*/**/*.json", "**/obj365*/**/*.json", "**/object365annotations/**/*"]:
    print(pat, sorted(glob.glob(f"/kaggle/input/{pat}", recursive=True))[:10])
for d in glob.glob("/kaggle/input/**/obj365val*", recursive=True)[:3] + glob.glob("/kaggle/input/datasets/jacoubreacher/*", recursive=True)[:3]:
    print("O365 dir", d, os.listdir(d)[:10] if os.path.isdir(d) else "")
print("== models")
M = {"dinov2_s_reg": ("vit_small_patch14_reg4_dinov2.lvd142m", {"img_size": 448}), "dinov3_b": ("vit_base_patch16_dinov3.lvd1689m", {"img_size": 448}),
     "dino1_b": ("vit_base_patch16_224.dino", {"img_size": 448}), "siglip2_b": ("vit_base_patch16_siglip_224.v2_webli", {"img_size": 448})}
for k, (n, kw) in M.items():
    try:
        m = timm.create_model(n, pretrained=True, num_classes=0, **kw).eval(); x = torch.randn(1, 3, 448, 448)
        with torch.no_grad(): t = m.forward_features(x); g = m.forward_head(t, pre_logits=True)
        print("OK", k, n, "tokens", tuple(t.shape), "prefix", m.num_prefix_tokens, "global", tuple(g.shape), "pool", getattr(m, "global_pool", None),
              "mean", m.pretrained_cfg.get("mean"), "std", m.pretrained_cfg.get("std"))
    except Exception as e: print("FAIL", k, n, repr(e)[:400])
try:
    from huggingface_hub import HfApi; i = HfApi().model_info("timm/vit_large_patch14_reg4_dinov2.lvd142m"); print("ViT-L reg available on HF:", i.id)
except Exception as e: print("ViT-L reg info FAIL", repr(e)[:200])
print("== iBOT")
for u in ["https://lf3-nlp-opensource.bytetos.com/obj/nlp-opensource/archive/2022/ibot/vitb_16/checkpoint_teacher.pth"]:
    try:
        t0 = time.time(); urllib.request.urlretrieve(u, "/kaggle/working/ibot_b16.pth"); sd = torch.load("/kaggle/working/ibot_b16.pth", map_location="cpu")
        print("downloaded", u, round(time.time() - t0), "s keys", list(sd.keys())[:5]); sd = sd.get("state_dict", sd.get("teacher", sd))
        sd = {k.replace("backbone.", "").replace("module.", ""): v for k, v in sd.items()}; print("sample keys", list(sd)[:8])
        m = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, img_size=448)
        from timm.models.vision_transformer import checkpoint_filter_fn
        sd2 = checkpoint_filter_fn({k: v for k, v in sd.items() if not k.startswith("head")}, m); r = m.load_state_dict(sd2, strict=False); print("load:", r)
    except Exception as e: print("iBOT FAIL", u, repr(e)[:400])
print("== L3A repo")
sh("git clone -q --depth 1 https://github.com/scut-zx/L3A /kaggle/working/L3A && ls /kaggle/working/L3A && grep -rn 'http' /kaggle/working/L3A/README.md | head -20; grep -n 'inplace\\|requirements' -r /kaggle/working/L3A/*.txt /kaggle/working/L3A/README.md | head")
sh("rm -rf /kaggle/working/L3A /kaggle/working/ibot_b16.pth")
print("DONE")
