"""Aggregate common-region rotation tests, unadapted transfer and matched controls."""
from metrics import *

counts = ["tp", "tn", "fp", "fn"]


def overview(df):
    r = stats(df[counts].sum())
    return {**r, "dice": df.dice.mean(), "mae": df.mae.mean()}


def source():
    out = []
    for src, tgt in [("STARE", "DRIVE"), ("DRIVE", "STARE"), ("DRIVE", "DRIVE")]:
        n = ds[tgt][1]
        grid = np.arange(n) - (n - 1) / 2
        disk = grid[:, None] ** 2 + grid[None, :] ** 2 <= 281**2
        for name, im, y in pairs(tgt):
            _, sl = pad(im, n)
            for deg in [0, -30, 30, -45, 45, -60, 60, 90, 180] if tgt == "DRIVE" else [0]:
                file = path / (src + "-" + tgt) / (name + "_" + str(deg) + ".npy")
                if not file.exists():
                    continue
                p = np.load(file)
                if deg == 0:
                    p0 = p
                else:
                    p = np.asarray(Image.fromarray(p).rotate(-deg, resample=Image.BILINEAR))
                for region in (["rect"] if deg == 0 else []) + (
                    ["circle"] if tgt == "DRIVE" else []
                ):
                    m = disk[sl] if region == "circle" else np.ones_like(y)
                    b = p[sl][m] > 0.5
                    b0 = p0[sl][m] > 0.5
                    out.append(
                        dict(
                            source=src,
                            target=tgt,
                            angle=deg,
                            region=region,
                            image=name,
                            **conf(b, y[m]),
                            dice=2 * (b & b0).sum() / (b.sum() + b0.sum()),
                            mae=np.abs(p[sl][m] - p0[sl][m]).mean(),
                        )
                    )
    save(out, "angle_by_image.csv")
    results = []
    for (s, t, a, r), x in pd.DataFrame(out).groupby(
        ["source", "target", "angle", "region"], sort=False
    ):
        if len(x) != (20 if t == "DRIVE" else 10):
            continue
        results.append(dict(source=s, target=t, angle=a, region=r, **overview(x)))
    save(results, "angle.csv")


def experimental():
    dfs = []
    summary = []
    for f in sorted(path.glob("*-eval.csv")):
        y = pd.read_csv(f, dtype={"image": str})
        y["study"] = f.name.split("-")[0]
        dfs.append(y)
    combined = pd.concat(dfs)
    for (s, u, seed, a, r), x in combined.groupby(["study", "arm", "seed", "angle", "region"]):
        assert len(x) == 20
        summary.append(dict(study=s, arm=u, seed=seed, angle=a, region=r, **overview(x)))
    save(summary, "control_seeds.csv")
    rows = []
    for (s, u, a, r), x in pd.DataFrame(summary).groupby(["study", "arm", "angle", "region"]):
        v = dict(study=s, arm=u, angle=a, region=r, n=len(x))
        for k in ("mIoU", "F1", "dice", "mae"):
            v[k] = x[k].mean()
            v[k + "_sd"] = x[k].std(ddof=1)
        rows.append(v)
    save(rows, "control_means.csv")
    ind = np.random.default_rng(20261213).integers(0, 20, (10000, 20))
    ci = []
    for (s, a, r), x in combined.groupby(["study", "angle", "region"]):

        def resample(arm):
            g = x[x.arm == arm].sort_values(["seed", "image"])
            if len(g) != 60:
                return None
            f = {k: g[k].to_numpy().reshape(3, 20) for k in counts}
            v = stats({k: z[:, ind].sum(2) for k, z in f.items()})["mIoU"].mean(0)
            point = stats({k: z.sum(1) for k, z in f.items()})["mIoU"].mean()
            return point, v

        for b, c in [
            ("fixed", "aug"),
            ("adaptive", "fixed"),
            ("adaptive", "constant"),
            ("learn", "equal"),
            ("scan", "local"),
        ]:
            bb, cc = resample(b), resample(c)
            if bb is None or cc is None:
                continue
            lo, hi = np.quantile(bb[1] - cc[1], [0.025, 0.975])
            ci.append(
                dict(
                    study=s,
                    angle=a,
                    region=r,
                    contrast=b + "-" + c,
                    mean=bb[0] - cc[0],
                    low=lo,
                    high=hi,
                )
            )
    if ci:
        save(ci, "control_intervals.csv")


if __name__ == "__main__":
    source()
    experimental()
