"""Fixed-budget supervised adaptation of a common STARE checkpoint to DRIVE."""
from controls import *


def adapt(seed, arms, steps=32):
    data = list(pairs("DRIVE", "train"))
    for arm in arms:
        name = f"transfer-{arm}-{seed}"
        if (path / (name + ".pt")).exists():
            continue
        torch.manual_seed(seed)
        net = model("STARE").train()
        net.apply(lambda m: m.eval() if isinstance(m, nn.BatchNorm2d) else None)
        opt = torch.optim.AdamW(net.parameters(), lr=0.00005, weight_decay=0.05)
        rng = random.Random(seed)
        records = []
        t = time.time()
        loss_arm = arm
        if arm == "constant":
            with open(path / f"transfer-adaptive-{seed}.csv") as fh:
                hits = sum(int(row["high"]) for row in csv.DictReader(fh))
            loss_arm = 0.3 + 0.4 * hits / (2 * steps)
            print(seed, arm, hits, loss_arm, flush=True)
        for i in range(steps):
            x, y, u, z, angles = batch(data, rng)
            opt.zero_grad(set_to_none=True)
            p, q = net(x), net(u)
            total, sup, mse, high = objective(p, y, q, z, angles, loss_arm)
            if not torch.isfinite(total):
                raise ArithmeticError(i)
            total.backward()
            opt.step()
            records.append(
                dict(
                    step=i + 1,
                    supervised=float(sup),
                    mse=float(mse),
                    high=int(high),
                    angle1=angles[0],
                    angle2=angles[1],
                )
            )
            if (i + 1) % 8 == 0 or i == 0:
                print(
                    seed,
                    arm,
                    i + 1,
                    round(float(sup), 4),
                    round((time.time() - t) / (i + 1), 4),
                    flush=True,
                )
        torch.save(net.state_dict(), path / (name + ".pt"))
        save(records, name + ".csv")


if __name__ == "__main__":
    for seed in (17, 29, 43):
        adapt(seed, sys.argv[1:])
