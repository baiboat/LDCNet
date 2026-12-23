"""Map-level scoring on the acquisition rectangle. No retinal FOV mask."""
from common import *
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from sklearn.metrics import roc_auc_score
import pandas as pd

base = Path(os.environ.get("LDC_BASELINES", "baselines"))
models = ["UNet", "ResUNet", "ATTUNet", "FSGNet", "LDCNet"]


def conf(b, y):
    return dict(tp=(b & y).sum(), tn=(~b & ~y).sum(), fp=(b & ~y).sum(), fn=(~b & y).sum())


def stats(c):
    a, d, b, e = [np.array(c[x], dtype=np.float64) for x in ("tp", "tn", "fp", "fn")]
    return dict(
        mIoU=0.5 * (a / (a + b + e) + d / (d + b + e)),
        F1=2 * a / (2 * a + b + e),
        Acc=(a + d) / (a + d + b + e),
        Sen=a / (a + e),
        MCC=(a * d - b * e) / np.sqrt((a + b) * (a + e) * (d + b) * (d + e)),
        Prec=a / (a + b),
        prev=(a + e) / (a + d + b + e),
    )


def baseline(d, net, name):
    loc = base / "model_ckpt" / net / (net + "_" + d)
    fn = list(loc.glob("*/" + name + "_2_argmax.png"))
    assert len(fn) == 1, fn
    im = np.asarray(Image.open(fn[0]))
    assert im.shape == (ds[d][1],) * 2 and set(np.unique(im)) == {0, 255}
    return im > 127


def windows(sk):
    # Full 8-neighbour graph. Only regular midpoints with five traceable
    # unit steps on each side contribute. No repeated vertices.
    a = np.pad(sk.astype(np.int8), 1)
    w = a.shape[1]
    ix = np.flatnonzero(a)
    off = np.array([-w - 1, -w, -w + 1, -1, 1, w - 1, w, w + 1])
    u = ix[:, None] + off
    mask = a.ravel()[u] > 0
    ok = mask.sum(axis=1) == 2
    near = np.full((a.size, 2), -1, dtype=int)
    near[ix[ok]] = u[ok][mask[ok]].reshape(-1, 2)
    mid = ix[ok]

    def side(k):
        prev = mid
        pts = [near[mid, k]]
        for j in range(4):
            adj = near[pts[-1]]
            nxt = np.where(adj[:, 0] == prev, adj[:, 1], adj[:, 0])
            prev = pts[-1]
            pts.append(nxt)
        return np.stack(pts, axis=1)

    ids = np.column_stack((side(0)[:, ::-1], mid, side(1)))
    ids = ids[(ids.min(axis=1) >= 0) & (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(axis=1)]
    return (ids // w - 1) * (w - 2) + (ids % w - 1)


def geometry(y):
    sk = skeletonize(y)
    distance = ndi.distance_transform_edt(y)
    thin = distance <= 2
    nearest = ndi.distance_transform_edt(~sk, return_distances=False, return_indices=True)
    narrow = thin[tuple(nearest)]
    windows_id = windows(sk)
    group = thin.ravel()[windows_id[:, 5]]
    return sk, narrow, thin, windows_id, group


def shape_scores(b, y, g):
    sk, nar, thin, win, z = g
    bs = skeletonize(np.ascontiguousarray(b))
    tprec = (bs & y).sum() / bs.sum()
    tsen = (sk & b).sum() / sk.sum()
    out = dict(clDice=2 * tprec * tsen / (tprec + tsen))
    hit = b.ravel()[win].all(axis=1)
    for letter, k in [("N", True), ("W", False)]:
        pix = y & (nar == k)
        line = sk & (thin == k)
        wn = z == k
        for metric, u, v in [("rec", b, pix), ("cov", b, line), ("intact", hit, wn)]:
            out[letter + metric] = (u & v).sum() / v.sum()
            out[letter + metric + "n"] = v.sum()
    return out


def run():
    totals = []
    pairscores = []
    comparison = []
    ci = []
    topol = []
    for d in ds:
        rows = []
        for name, im, y in pairs(d):
            print(d, name, flush=True)
            img, sl = pad(im, ds[d][1])
            yfull = np.zeros((img.height, img.width), bool)
            yfull[sl] = y
            b = original(d, name)
            prob = np.load(path / (d + "-" + d) / (name + "_0.npy"))
            g = geometry(y)
            for net in models:
                b0 = b if net == "LDCNet" else baseline(d, net, name)
                c = conf(b0[sl], y)
                r = dict(dataset=d, image=name, model=net, **c, **stats(c))
                rows.append(r)
                pairscores.append(r)
                if net in models:
                    topol.append(
                        dict(dataset=d, image=name, model=net, **shape_scores(b0[sl], y, g))
                    )
            for variant, pred, target in [
                ("padded", b, yfull),
                ("rectangle", b[sl], y),
                ("CPU", prob[sl] > 0.5, y),
            ]:
                c = conf(pred, target)
                comparison.append(
                    dict(
                        dataset=d,
                        image=name,
                        region=variant,
                        **c,
                        **stats(c),
                        auc=roc_auc_score(y.ravel(), prob[sl].ravel())
                        if variant == "CPU"
                        else np.nan,
                        diff=int(((prob > 0.5) != b).sum()),
                        N=b.size,
                    )
                )
        df = pd.DataFrame(rows)
        indices = np.arange(len(df) // len(models))
        rng = np.random.default_rng(20261213)
        ng = len(indices) // 2 if d == "CHASE_DB1" else len(indices)
        sample = rng.integers(0, ng, (10000, ng))
        if d == "CHASE_DB1":
            sample = np.stack([sample * 2, sample * 2 + 1], axis=2).reshape(10000, -1)

        def boot(v):
            return stats({k: v[k].to_numpy()[sample].sum(1) for k in ["tp", "tn", "fp", "fn"]})[
                "mIoU"
            ]

        ref = df[df.model == "LDCNet"]
        rr = boot(ref)
        for net in models:
            r = df[df.model == net]
            c = r[["tp", "tn", "fp", "fn"]].sum().to_dict()
            totals.append(dict(dataset=d, model=net, **c, **stats(c), macroF1=r.F1.mean()))
            delta = rr - boot(r) if net != "LDCNet" else rr
            point = stats(ref[["tp", "tn", "fp", "fn"]].sum())["mIoU"]
            if net != "LDCNet":
                point -= stats(c)["mIoU"]
            ci.append(
                dict(
                    dataset=d,
                    comparison=net,
                    est=point,
                    low=np.quantile(delta, 0.025),
                    high=np.quantile(delta, 0.975),
                )
            )
        save(totals, "common.csv")
        save(pairscores, "images.csv")
        save(comparison, "regions.csv")
        save(ci, "bootstrap.csv")
        save(topol, "caliber_by_image.csv")
    df = pd.DataFrame(topol)
    df.groupby(["dataset", "model"])[
        ["clDice", "Nrec", "Ncov", "Nintact", "Wrec", "Wcov", "Wintact"]
    ].mean().to_csv(path / "caliber.csv")
    df = pd.DataFrame(comparison)
    summary = []
    for (d, k), x in df.groupby(["dataset", "region"]):
        c = x[["tp", "tn", "fp", "fn"]].sum().to_dict()
        summary.append(
            dict(
                dataset=d,
                region=k,
                **c,
                **stats(c),
                auc=x.auc.mean(),
                macroF1=x.F1.mean(),
                diff=x["diff"].sum(),
                N=x.N.sum(),
            )
        )
    save(summary, "areas.csv")


if __name__ == "__main__":
    run()
