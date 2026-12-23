import os, sys, time, csv, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from ldcnet import FundusVesselSeg

root = Path(os.environ.get("LDC_ROOT", "."))
path = Path(os.environ.get("LDC_OUT", "run"))
path.mkdir(parents=True, exist_ok=True)
ds = {
    "DRIVE": ("light_drive_best", 608),
    "STARE": ("light_STARE_best", 704),
    "CHASE_DB1": ("light_chasebest3", 1024),
    "HRF": ("light_HRF_best", 1344),
}
device = os.environ.get("LDC_DEVICE", "cpu")
torch.set_num_threads(int(os.environ.get("LDC_THREADS", "6")))


def checkpoint(d):
    return next((root / "model_ckpt" / "LDCNet_result" / ds[d][0]).glob("*.pt"))


def model(d):
    net = FundusVesselSeg(str(root / "models/FastSAM/weights/FastSAM-s.pt"), device=device)
    net.load_state_dict(
        torch.load(checkpoint(d), map_location="cpu", weights_only=True), strict=True
    )
    net.to(device=device, memory_format=torch.channels_last).eval()
    net.fastsam_encoder.model.model.to(memory_format=torch.channels_last)
    return net


def pairs(d, split="val"):
    base = root / "dataset" / d / split
    x, y = [
        sorted(f for f in (base / k).glob("*") if not f.name.startswith("."))
        for k in ("input", "label")
    ]
    assert len(x) == len(y) > 0
    for a, b in zip(x, y):
        assert b.name.startswith(a.stem), (a, b)
        yield a.stem, Image.open(a).convert("RGB"), np.array(Image.open(b).convert("L")) >= 128


def pad(im, n):
    w, h = im.size
    t, l = (n - h) // 2, (n - w) // 2
    return ImageOps.expand(im, (l, t, n - w - l, n - h - t)), (slice(t, t + h), slice(l, l + w))


def tensor(im):
    x = torch.tensor(np.array(im), device=device, dtype=torch.float32) / 255.0
    x = (x - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor([0.229, 0.224, 0.225])
    return x.permute(2, 0, 1).unsqueeze(0)


def predict(net, img):
    with torch.inference_mode():
        return net(tensor(img))[0, 0].cpu().numpy()


def original(d, name):
    return np.array(Image.open(checkpoint(d).with_suffix("") / (name + "_2_argmax.png"))) > 127


def save(rows, p):
    with open(path / p, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        net = model(d)
        print(
            "trainable",
            sum(p.numel() for p in net.parameters()),
            "frozen",
            sum(p.numel() for p in net.fastsam_encoder.model.model.parameters()),
        )
        name, im, y = next(pairs(d))
        img, sl = pad(im, ds[d][1])
        for j in range(2):
            t = time.time()
            p = predict(net, img)
            b = original(d, name)
            print(
                d,
                name,
                "seconds",
                time.time() - t,
                "diff",
                np.sum((p > 0.5) != b),
                (p > 0.5).sum(),
                b.sum(),
                p.max(),
            )
