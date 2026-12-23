"""Evaluate the terminal checkpoint of each independent DRIVE adaptation run."""
from structural import *


def evaluate(tag, seed, arm, angles):
    key = f"{tag}-{arm}-{seed}"
    rowpath = path / (key + "-eval.csv")
    if rowpath.exists():
        return
    if not (path / (key + ".pt")).exists():
        raise FileNotFoundError(key)
    net = reset(seed, arm) if tag == "structure" else model("STARE")
    net.load_state_dict(torch.load(path / (key + ".pt"), map_location="cpu", weights_only=True))
    net.eval()
    out = []
    n = 608
    grid = np.arange(n) - (n - 1) / 2
    disk = (grid[:, None] ** 2 + grid[None, :] ** 2) <= (281**2)
    t = time.time()
    for name, im, label in pairs("DRIVE"):
        img, sl = pad(im, n)
        for deg in angles:
            u = img.rotate(deg, resample=Image.BILINEAR) if deg else img
            p = predict(net, u)
            if deg == 0:
                p0 = p
            else:
                p = np.asarray(Image.fromarray(p).rotate(-deg, resample=Image.BILINEAR))
            if not np.isfinite(p).all():
                raise ArithmeticError(key)
            for scope in ["rect", "circle"] if deg == 0 else ["circle"]:
                mask = disk[sl] if scope == "circle" else np.ones_like(label)
                y = label[mask]
                b = p[sl][mask] > 0.5
                f = p0[sl][mask] > 0.5
                out.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        image=name,
                        angle=deg,
                        region=scope,
                        tp=(b & y).sum(),
                        tn=(~b & ~y).sum(),
                        fp=(b & ~y).sum(),
                        fn=(~b & y).sum(),
                        dice=2 * (b & f).sum() / max(1, b.sum() + f.sum()),
                        mae=np.abs(p0[sl][mask] - p[sl][mask]).mean(),
                    )
                )
        if int(name) % 5 == 0 or int(name) == 1:
            print(key, name, round(time.time() - t, 2), flush=True)
    save(out, key + "-eval.csv")


if __name__ == "__main__":
    tag = sys.argv[1]
    for seed in (17, 29, 43):
        for arm in sys.argv[2:]:
            evaluate(tag, seed, arm, [0, 30, 90] if tag == "transfer" else [0])
