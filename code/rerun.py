"""Generate score maps for paired analysis. Preserve full precision."""
from common import *


def run(src, tgt, angles):
    net = model(src)
    base = path / (src + "-" + tgt)
    base.mkdir(exist_ok=True)
    for name, im, y in pairs(tgt):
        img, sl = pad(im, ds[tgt][1])
        for deg in angles:
            dest = base / (name + "_" + str(deg) + ".npy")
            if dest.exists():
                continue
            t = time.time()
            a = img.rotate(deg, resample=Image.BILINEAR) if deg else img
            p = predict(net, a)
            if not np.isfinite(p).all():
                raise ValueError(name)
            np.save(dest, p)
            print(
                src,
                tgt,
                name,
                deg,
                "%.2fs" % (time.time() - t),
                "different pixels:",
                np.sum((p > 0.5) != original(tgt, name)) if deg == 0 and src == tgt else "-",
                flush=True,
            )


if __name__ == "__main__":
    for a in sys.argv[1:]:
        src, tgt, *angles = a.split(":")
        run(src, tgt, [int(x) for x in angles])
