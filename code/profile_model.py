"""Run one input size per process. Count the two modules separately."""
import resource
from common import *
from collections import Counter
from torch import nn


def profile(d):
    net = model(d)
    sam = net.fastsam_encoder.model.model
    counts = Counter()
    hooks = []

    def attach(group):
        def hook(m, x, y):
            if isinstance(m, nn.Linear):
                counts[group + "_linear"] += 2 * y.numel() * m.in_features
            elif isinstance(m, nn.ConvTranspose2d):
                counts[group + "_conv"] += (
                    2 * x[0].numel() * (m.out_channels // m.groups) * int(np.prod(m.kernel_size))
                )
            else:
                counts[group + "_conv"] += (
                    2 * y.numel() * (m.in_channels // m.groups) * int(np.prod(m.kernel_size))
                )

        return hook

    for prefix, module in [("ldc", net), ("fastsam", sam)]:
        counts[prefix + "_params"] = sum(v.numel() for v in module.parameters())
        for m in module.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv1d, nn.ConvTranspose2d)):
                hooks.append(m.register_forward_hook(attach(prefix)))
    N = ds[d][1]
    img, sl = pad(next(pairs(d))[1], N)
    x = tensor(img)
    with torch.inference_mode():
        y = net(x)
        assert y.shape == (1, 1, N, N)
    counts["ssm"] = 192 * (N // 8) ** 2 * (7 * 10 + 2)
    for h in hooks:
        h.remove()
    counts["weights_bytes"] = (
        checkpoint(d).stat().st_size + (root / "models/FastSAM/weights/FastSAM-s.pt").stat().st_size
    )
    counts["peak_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    counts["GFLOPs"] = (
        sum(counts[k] for k in ("ldc_conv", "ldc_linear", "fastsam_conv", "fastsam_linear", "ssm"))
        / 1e9
    )
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            y = net(x)
        torch.cuda.synchronize()
        counts["CUDA_alloc_bytes"] = torch.cuda.max_memory_allocated()
    print(d, counts, flush=True)
    save([dict(dataset=d, side=N, **counts)], "profile-" + d + ".csv")


if __name__ == "__main__":
    profile(sys.argv[1])
