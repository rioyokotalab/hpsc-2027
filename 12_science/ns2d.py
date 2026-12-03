"""2-D incompressible Navier-Stokes in vorticity form on the periodic unit square.
dw/dt + u.grad(w) = nu lap(w) + f,  u = (dpsi/dy, -dpsi/dx),  -lap(psi) = w.
Pseudo-spectral (FFT) with 2/3 dealiasing and Crank-Nicolson for viscosity: the set-up of
Li et al. 2021 (FNO), forcing f = 0.1 (sin 2pi(x+y) + cos 2pi(x+y)), initial vorticity from a
Gaussian random field N(0, 7^{3/2} (-lap + 49)^{-2.5})."""
import math, torch

def grf(batch, s, gen, device, alpha=2.5, tau=7.0):
    k = torch.fft.fftfreq(s, d=1.0 / s, device=device)
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    sigma = tau ** (0.5 * (2 * alpha - 2))
    sqrt_eig = s * s * sigma * (4 * math.pi ** 2 * (kx ** 2 + ky ** 2) + tau ** 2) ** (-alpha / 2)
    sqrt_eig[0, 0] = 0.0
    xi = torch.randn(batch, s, s, 2, generator=gen, device=device, dtype=torch.float64)
    coef = sqrt_eig * torch.complex(xi[..., 0], xi[..., 1])
    return torch.fft.ifft2(coef).real

def forcing(s, device):
    t = torch.arange(s, device=device, dtype=torch.float64) / s
    X, Y = torch.meshgrid(t, t, indexing="ij")
    return 0.1 * (torch.sin(2 * math.pi * (X + Y)) + torch.cos(2 * math.pi * (X + Y)))

class Spectral:
    def __init__(self, s, nu, dt, device, dtype=torch.float64):
        self.s, self.nu, self.dt = s, nu, dt
        k = torch.fft.fftfreq(s, d=1.0 / s, device=device)
        kx, ky = torch.meshgrid(k, k, indexing="ij")
        kx, ky = kx[:, : s // 2 + 1], ky[:, : s // 2 + 1]
        lap = 4 * math.pi ** 2 * (kx ** 2 + ky ** 2)
        lap[0, 0] = 1.0
        cd = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.ikx = (2j * math.pi * kx).to(cd); self.iky = (2j * math.pi * ky).to(cd)
        self.inv_lap = (1.0 / lap).to(dtype); self.inv_lap[0, 0] = 0.0
        self.lap = lap.to(dtype)
        self.mask = ((kx.abs() <= 2.0 / 3.0 * (s // 2)) & (ky.abs() <= 2.0 / 3.0 * (s // 2))).to(dtype)
        self.f_h = torch.fft.rfft2(forcing(s, device).to(dtype))
        self.dtype = dtype
    def run(self, w, T, record=1.0):
        """Advance w (batch, s, s) to time T; return snapshots every `record` time units."""
        w_h = torch.fft.rfft2(w.to(self.dtype))
        a = (1 - 0.5 * self.dt * self.nu * self.lap); b = 1.0 / (1 + 0.5 * self.dt * self.nu * self.lap)
        steps = round(T / self.dt); every = round(record / self.dt); out = []
        for n in range(1, steps + 1):
            psi_h = w_h * self.inv_lap
            u = torch.fft.irfft2(self.iky * psi_h, s=(self.s, self.s))
            v = torch.fft.irfft2(-self.ikx * psi_h, s=(self.s, self.s))
            wx = torch.fft.irfft2(self.ikx * w_h, s=(self.s, self.s))
            wy = torch.fft.irfft2(self.iky * w_h, s=(self.s, self.s))
            F_h = torch.fft.rfft2(u * wx + v * wy) * self.mask
            w_h = (-self.dt * F_h + self.dt * self.f_h + a * w_h) * b
            if n % every == 0:
                out.append(torch.fft.irfft2(w_h, s=(self.s, self.s)))
        return torch.stack(out, 1)

def downsample(w, s_out):
    """Spectral truncation of (..., s, s) to (..., s_out, s_out)."""
    s = w.shape[-1]
    if s == s_out: return w
    W = torch.fft.rfft2(w)
    h = s_out // 2
    Wc = torch.cat([W[..., :h, : h + 1], W[..., -h:, : h + 1]], dim=-2)
    return torch.fft.irfft2(Wc, s=(s_out, s_out)) * (s_out * s_out) / (s * s)

def resample(w, s_out):
    """Spectral resampling of (..., s, s) to (..., s_out, s_out): truncate or zero-pad the Fourier modes."""
    s = w.shape[-1]
    if s_out <= s: return downsample(w, s_out)
    W = torch.fft.rfft2(w); h = s // 2
    P = torch.zeros(*w.shape[:-2], s_out, s_out // 2 + 1, dtype=W.dtype, device=w.device)
    P[..., :h, : h + 1] = W[..., :h, : h + 1]; P[..., -h:, : h + 1] = W[..., -h:, : h + 1]
    return torch.fft.irfft2(P, s=(s_out, s_out)) * (s_out * s_out) / (s * s)
