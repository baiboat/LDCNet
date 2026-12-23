"""Independent, fixed-budget DRIVE controls. No images from 01-20 enter training."""
from common import *
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as VF, InterpolationMode
import math, random


class MatchedConv(nn.Module):
    def __init__(self, n):
        super().__init__()
        hidden = round((n - 1) / (192 + 9 + 192))
        self.net = nn.Sequential(
            nn.Conv2d(192, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, 192, 1, bias=False),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        return x + self.scale * self.net(x)


class MeanFusion(nn.Module):
    def forward(self, g, l):
        out = l.copy()
        for k, v in g.items():
            out[k] = (
                F.interpolate(v, size=l[k].shape[-2:], mode="bilinear", align_corners=False) + l[k]
            ) * 0.5
        return out


def batch(data, rng, n=96, bs=2):
    im0, ym0, im1, ym1, angles = [], [], [], [], []
    for _ in range(bs):
        _, img, label = rng.choice(data)
        x = rng.randint(0, img.width - n)
        y = rng.randint(0, img.height - n)
        im = img.crop((x, y, x + n, y + n))
        ym = Image.fromarray(label[y : y + n, x : x + n].astype(np.uint8))
        if rng.random() < 0.5:
            im, ym = ImageOps.mirror(im), ImageOps.mirror(ym)
        deg = rng.uniform(-45, 45)
        im0.append(tensor(im))
        ym0.append(np.array(ym))
        im1.append(tensor(im.rotate(deg, resample=Image.BILINEAR)))
        ym1.append(np.array(ym.rotate(deg, resample=Image.NEAREST)))
        angles.append(deg)
    convert = lambda v: torch.tensor(np.stack(v), device=device, dtype=torch.float32)[:, None]
    return torch.cat(im0), convert(ym0), torch.cat(im1), convert(ym1), angles


def loss(p, y):
    return F.binary_cross_entropy(p, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)


def objective(p, y, q, z, angles, arm):
    sup = 0.5 * (loss(p, y) + loss(q, z))
    aligned = torch.cat(
        [
            VF.rotate(v[None], -a, interpolation=InterpolationMode.BILINEAR, fill=0)
            for v, a in zip(q, angles)
        ]
    )
    mse = (aligned - p).square().mean((1, 2, 3))
    dice = (2 * (p.detach() * y).sum((1, 2, 3)) + 1) / (
        p.detach().sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1
    )
    weight = torch.ones_like(mse)
    if isinstance(arm, float):
        weight.fill_(arm)
    if arm in ("aug", "meanaug"):
        weight.zero_()
    elif arm == "adaptive":
        weight = torch.where(dice < 0.85, 0.3, 0.7)
    return (
        sup + 0.5 * (weight * mse).mean(),
        sup.detach(),
        mse.detach().mean(),
        (dice >= 0.85).sum(),
    )
