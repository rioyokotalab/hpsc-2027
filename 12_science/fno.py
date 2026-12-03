"""FNO-2D for 2-D Navier-Stokes (after Li et al. 2021, 'fourier_2d_time'): input = the last t_in vorticity
snapshots + (x, y) (we use t_in = 1); output = the next snapshot; rolled out autoregressively."""
import torch, torch.nn as nn, torch.nn.functional as F

class SpectralConv2d(nn.Module):
    """Multiply the lowest `modes` Fourier modes by learned complex weights (channel mixing per mode)."""
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.modes = modes
        scale = 1 / (cin * cout)
        self.w1 = nn.Parameter(scale * torch.rand(cin, cout, modes, modes, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(cin, cout, modes, modes, dtype=torch.cfloat))
    def forward(self, x):                      # x: (b, c, s, s)
        b, c, s1, s2 = x.shape; m = self.modes
        x_ft = torch.fft.rfft2(x)
        out = torch.zeros(b, self.w1.shape[1], s1, s2 // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m, :m], self.w1)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m:, :m], self.w2)
        return torch.fft.irfft2(out, s=(s1, s2))

class FNO2d(nn.Module):
    def __init__(self, modes=12, width=20, t_in=10, layers=4):
        super().__init__()
        self.lift = nn.Linear(t_in + 2, width)
        self.spec = nn.ModuleList(SpectralConv2d(width, width, modes) for _ in range(layers))
        self.pw = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.proj1 = nn.Linear(width, 128); self.proj2 = nn.Linear(128, 1)
    def forward(self, x):                      # x: (b, s, s, t_in)
        b, s, _, _ = x.shape
        g = torch.linspace(0, 1, s, device=x.device)
        gx, gy = torch.meshgrid(g, g, indexing="ij")
        x = torch.cat([x, gx.expand(b, s, s)[..., None], gy.expand(b, s, s)[..., None]], -1)
        x = self.lift(x).permute(0, 3, 1, 2)
        for k, (sc, pw) in enumerate(zip(self.spec, self.pw)):
            x = sc(x) + pw(x)
            if k < len(self.spec) - 1: x = F.gelu(x)
        x = x.permute(0, 2, 3, 1)
        return self.proj2(F.gelu(self.proj1(x)))[..., 0]

def rollout(model, w_in, steps):
    """w_in: (b, s, s, t_in) -> (b, s, s, steps)"""
    outs = []; x = w_in
    for _ in range(steps):
        y = model(x); outs.append(y)
        x = torch.cat([x[..., 1:], y[..., None]], -1)
    return torch.stack(outs, -1)

def rel_l2(a, b):                              # per sample relative L2 over all but batch
    return (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)
