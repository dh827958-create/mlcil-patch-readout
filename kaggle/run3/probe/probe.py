import os, glob, json, subprocess, time, urllib.request, collections
t0 = time.time(); R = {}
roots = sorted(glob.glob("/kaggle/input/**/obj365val*", recursive=True))[:3]; print("roots", roots)
cnt = collections.Counter(); nonjpg = []; dirs = collections.Counter()
for r, ds, fs in os.walk("/kaggle/input"):
    for f in fs:
        e = os.path.splitext(f)[1].lower(); cnt[e] += 1
        if e not in (".jpg", ".jpeg", ".png"): nonjpg.append(os.path.join(r, f))
        else: dirs[r.split("/kaggle/input/")[-1].split("/")[0:4].__str__()] += 0
print("extensions", dict(cnt)); print("non-image files", nonjpg[:50])
jpgs = glob.glob("/kaggle/input/**/obj365val/**/*.jpg", recursive=True) or [p for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True)]
print("n jpg", len(jpgs), jpgs[:3]); pref = collections.Counter(os.path.basename(p).split("_")[1] for p in jpgs[:200000] if "_" in os.path.basename(p)); print("name prefixes", dict(pref))
for url in ["https://dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365%E6%95%B0%E6%8D%AE%E9%9B%86/val/zhiyuan_objv2_val.json"]:
    try:
        req = urllib.request.Request(url, method="HEAD"); r = urllib.request.urlopen(req, timeout=60); print("HEAD", url, r.status, r.headers.get("Content-Length"))
        urllib.request.urlretrieve(url, "/kaggle/working/zhiyuan_objv2_val.json"); J = json.load(open("/kaggle/working/zhiyuan_objv2_val.json"))
        ims = J["images"]; print("val json images", len(ims), "annotations", len(J["annotations"]), "categories", len(J["categories"]), ims[0])
        names = set(os.path.basename(p) for p in jpgs); fn = [os.path.basename(i["file_name"]) for i in ims]; print("json images present on disk", sum(f in names for f in fn))
        os.remove("/kaggle/working/zhiyuan_objv2_val.json")
    except Exception as e: print("download failed", url, repr(e))
print("seconds", time.time() - t0)
