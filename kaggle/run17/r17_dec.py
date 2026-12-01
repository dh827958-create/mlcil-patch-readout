# RUN 17 decoder process (one per GPU, restarted for every data pass): read + nvjpeg decode + 448x448 stretch + normalisation, exactly the operations of
# worker_nb1.py / BB.decode + BB.preprocess, on the same GPU; returns the preprocessed batch on the CPU. Running it in a short-lived process releases the
# GPU memory that torchvision's nvjpeg decoder keeps allocating (outside the PyTorch allocator) in a long-lived process.
def loop(gpu, half, mean, std, size, req, res):
    import torch, torch.nn.functional as Fn
    from torchvision.io import decode_jpeg, decode_image, read_file, ImageReadMode
    dev = torch.device(f"cuda:{gpu}") if gpu is not None else torch.device("cpu"); M = torch.tensor(mean, device=dev).view(1, 3, 1, 1); SD = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    while (job := req.get()) is not None:
        k, files = job; datas = [read_file(f) for f in files]; fb = 0; imgs = None
        if dev.type == "cuda":
            try: imgs = decode_jpeg(datas, mode=ImageReadMode.RGB, device=dev)
            except Exception: imgs = None
        if imgs is None:
            imgs = []
            for d in datas:
                try:
                    if dev.type != "cuda": raise RuntimeError
                    imgs.append(decode_jpeg(d, mode=ImageReadMode.RGB, device=dev))
                except Exception:
                    if dev.type == "cuda": fb += 1
                    imgs.append(decode_image(d, mode=ImageReadMode.RGB).to(dev))
        xs = [Fn.interpolate(im[None].float(), size=(size, size), mode="bicubic", antialias=True, align_corners=False) for im in imgs]
        x = (torch.cat(xs).clamp_(0, 255) / 255 - M) / SD; x = x.half() if half else x
        res.put((k, x.cpu().numpy(), fb)); del imgs, xs, x   # numpy: copied through the pipe (no shared-memory handles)
