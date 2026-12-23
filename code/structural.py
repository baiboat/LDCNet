"""Paired structural interventions. Each pair starts with identical predictions."""
from controls import *
from ldcnet import Mamba2d


def reset(seed, arm):
    net = model("STARE").train()
    torch.manual_seed(seed)
    if arm == "equal":
        net.feature_selector = MeanFusion()
    if arm == "learn":
        for head in net.feature_selector.scale_selectors.values():
            nn.init.zeros_(head[1].weight)
    if arm in ("scan", "local"):
        layer = net.resunet_convmamba_backbone.bottleneck
        count = sum(p.numel() for p in layer[1].parameters())
        if arm == "scan":
            layer[1] = Mamba2d(192, d_state=10, d_conv=3, expand=1)
            nn.init.zeros_(layer[1].res_scale)
        else:
            layer[1] = MatchedConv(count)
            nn.init.zeros_(layer[1].scale)
    net.to(device=device, memory_format=torch.channels_last)
    net.apply(lambda m: m.eval() if isinstance(m, nn.BatchNorm2d) else None)
    return net


def run(seed, arm):
    name = f"structure-{arm}-{seed}"
    if (path / (name + ".pt")).exists():
        return
    tr = list(pairs("DRIVE", "train"))
    net = reset(seed, arm)
    print(seed, arm, "parameters", sum(t.numel() for t in net.parameters()), flush=True)
    new, old = [], []
    for k, v in net.named_parameters():
        if (arm == "learn" and k.startswith("feature_selector.")) or (
            arm in ("scan", "local") and ".bottleneck.1." in k
        ):
            new.append(v)
        else:
            old.append(v)
    opt = torch.optim.AdamW(
        [dict(params=old, lr=0.00005), dict(params=new, lr=0.001)], weight_decay=0.05
    )
    rng = random.Random(seed)
    logs = []
    t = time.time()
    for i in range(32):
        x, y, u, z, angles = batch(tr, rng)
        opt.zero_grad(set_to_none=True)
        total, sup, mse, high = objective(net(x), y, net(u), z, angles, "fixed")
        if not torch.isfinite(total):
            raise ArithmeticError(i)
        total.backward()
        opt.step()
        logs.append(
            dict(
                step=i + 1,
                supervised=float(sup),
                mse=float(mse),
                high=int(high),
                angle1=angles[0],
                angle2=angles[1],
            )
        )
        if i in [0, 15, 31]:
            print(
                seed,
                arm,
                i + 1,
                round(float(sup), 6),
                round((time.time() - t) / (i + 1), 4),
                flush=True,
            )
    torch.save(net.state_dict(), path / (name + ".pt"))
    save(logs, name + ".csv")


if __name__ == "__main__":
    for seed in (17, 29, 43):
        for arm in sys.argv[1:]:
            run(seed, arm)
