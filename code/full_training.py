"""Reference implementation of the original two-view training procedure.
Use only the training partition for any new internal validation split.
The default below reconstructs the original selection on val.
"""
from common import *
from controls import objective
from dataloader import Image2ImageLoader_zero_pad
from types import SimpleNamespace
from torch.utils.data import DataLoader
import math, argparse


def epoch_data(d):
    args = SimpleNamespace(
        input_size=[ds[d][1]] * 2,
        n_classes=1,
        input_space="RGB",
        transform_blur=True,
        transform_jitter=True,
        transform_hflip=True,
        transform_perspective=True,
        transform_cutmix=True,
        transform_rand_resize=True,
        transform_rand_crop=288,
    )
    base = root / "dataset" / d / "train"
    return Image2ImageLoader_zero_pad(str(base / "input"), str(base / "label"), "train", args=args)


def fit(d, epochs, smoke):
    net = FundusVesselSeg(str(root / "models/FastSAM/weights/FastSAM-s.pt"), device=device)
    net.to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.05)
    data = DataLoader(
        epoch_data(d), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(3407)
    )
    period = 200 if d in ["DRIVE", "CHASE_DB1"] else 300
    total = 20000 * len(data)
    warm = 20 * len(data)

    def scale(step):
        if step < warm:
            return step / warm
        return 0.5 * (1 + math.cos(2 * math.pi * 20000 / period * (step - warm) / (total - warm)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, scale)
    best = 0.0
    last = 0
    for epoch in range(1, epochs + 1):
        net.train()
        for (x, _), (y, _), (u, _), (z, _), angles in data:
            x, y, u, z = [a.to(device).float() for a in (x, y, u, z)]
            opt.zero_grad(set_to_none=True)
            loss, base, mse, _ = objective(net(x), y, net(u), z, angles.tolist(), "fixed")
            if not torch.isfinite(loss):
                raise ArithmeticError(epoch)
            loss.backward()
            opt.step()
            scheduler.step()
            if smoke:
                print(d, tuple(x.shape), float(base), float(mse), float(loss))
                return
        net.eval()
        scores = []
        for name, im, y in pairs(d):
            img, sl = pad(im, ds[d][1])
            b = predict(net, img) > 0.5
            scores.append(2 * (b[sl] & y).sum() / (b.sum() + y.sum()))
        score = float(np.mean(scores))
        print(epoch, score, flush=True)
        if score > best:
            best = score
            last = epoch
            torch.save(net.state_dict(), path / (d + "-refit.pt"))
        if epoch - last > 4 * period:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=list(ds))
    p.add_argument("--epochs", type=int, default=20000)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    fit(a.dataset, a.epochs, a.smoke)
