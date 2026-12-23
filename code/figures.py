"""Plot the central 192 pixels of the lower median F1 image per dataset."""
from metrics import *

dest = Path(os.environ.get("LDC_FIGURES", "panels"))
dest.mkdir(exist_ok=True)
df = pd.read_csv(path / "images.csv", dtype={"image": str})
for j, d in enumerate(ds):
    f = df[(df.dataset == d) & (df.model == "LDCNet")].sort_values("F1")
    key = f.iloc[(len(f) - 1) // 2].image
    name, im, y = next(r for r in pairs(d) if r[0] == key)
    n = ds[d][1]
    _, sl = pad(im, n)
    H, W = y.shape
    area = (slice(H // 2 - 96, H // 2 + 96), slice(W // 2 - 96, W // 2 + 96))
    b = original(d, name)[sl]

    def error(b):
        x = np.zeros((H, W, 3), np.uint8)
        x[y & b] = [233, 235, 235]
        x[y & ~b] = [252, 144, 38]
        x[~y & b] = [58, 173, 246]
        return x

    def export(k, x):
        if x.dtype == np.bool_:
            x = x.astype(np.uint8) * 255
        Image.fromarray(x[area]).save(dest / (k + ".png"))

    print(j, d, name, f.iloc[(len(f) - 1) // 2].F1, W // 2 - 96, H // 2 - 96)
    for i, v in enumerate(
        [
            np.array(im),
            y,
            baseline(d, "UNet", name)[sl],
            baseline(d, "ATTUNet", name)[sl],
            baseline(d, "FSGNet", name)[sl],
            b,
            error(b),
        ]
    ):
        export("panel%d%d" % (j, i), v)
    if d == "DRIVE":
        for i, deg in enumerate([0, 30, 45, 60, 90, 180]):
            p = np.load(path / "DRIVE-DRIVE" / (name + "_" + str(deg) + ".npy"))
            if deg == 0:
                p0 = p[sl]
            else:
                p = np.asarray(Image.fromarray(p).rotate(-deg, resample=Image.BILINEAR))
            export("err%d" % i, error(p[sl] > 0.5))
            export("dif%d" % i, (np.abs(p[sl] - p0) * 255).round().astype("uint8"))
