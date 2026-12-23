"""FP32 reference implementation for the archived LDCNet state dictionaries."""
import hashlib, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class FastSAM:
    """Keep the original two-file layout. Capture four outputs before the head."""

    def __init__(self, path, device):
        path = Path(path)
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "e9034d7478a8e9d1bfb57b51592e521a253287c7cdcf79258f61ea6d68584a0d"
        ):
            raise ValueError("Expected the FastSAM-s checkpoint specified in the README")
        import ultralytics

        self.model = (
            torch.load(path, map_location="cpu", weights_only=False)["model"]
            .float()
            .eval()
            .to(device)
        )
        self.values = {}
        for i in (1, 15, 18, 21):
            self.model.model[i].register_forward_hook(self._capture)

    def _capture(self, module, inputs, out):
        self.values[module.i] = out

    @torch.no_grad()
    def __call__(self, x, **kwargs):
        self.model(x)
        return [self.values.pop(i) for i in (15, 18, 21, 1)]


@torch.jit.script
def scan(a, b, c):
    state = torch.zeros_like(a[:, 0])
    out = torch.empty_like(a[:, :, :, 0])
    for j in range(a.size(1)):
        state = state * a[:, j] + b[:, j]
        out[:, j] = (state * c[:, j, None, :]).sum(-1)
    return out


class Mamba(nn.Module):
    """Single forward selective scan, with the original Mamba parameter names."""

    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        h = d_model * expand
        r = math.ceil(d_model / 16)
        self.r, self.n = r, d_state
        self.in_proj = nn.Linear(d_model, 2 * h, bias=False)
        self.conv1d = nn.Conv1d(h, h, d_conv, groups=h, padding=d_conv - 1)
        self.x_proj = nn.Linear(h, r + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(r, h)
        self.A_log = nn.Parameter(torch.arange(1, d_state + 1).float().log().repeat(h, 1))
        self.D = nn.Parameter(torch.ones(h))
        self.out_proj = nn.Linear(h, d_model, bias=False)

    def forward(self, x):
        z, g = self.in_proj(x).chunk(2, dim=-1)
        z = F.silu(self.conv1d(z.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2))
        dt, B, C = self.x_proj(z).split([self.r, self.n, self.n], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -self.A_log.exp()
        a = (dt.unsqueeze(-1) * A).exp()
        b = (dt.unsqueeze(-1) * B.unsqueeze(2)) * z.unsqueeze(-1)
        if torch.is_grad_enabled():
            h = torch.zeros_like(a[:, 0])
            states = []
            for decay, add in zip(a.unbind(1), b.unbind(1)):
                h = h * decay + add
                states.append(h)
            y = (torch.stack(states, dim=1) * C.unsqueeze(2)).sum(-1)
        else:
            y = scan(a, b, C)
        return self.out_proj((y + self.D * z) * F.silu(g))
