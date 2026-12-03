"""The same flow solved the '12 steps' way: finite differences on the grid.
Vorticity: forward Euler in time, first-order upwind for advection, 5-point Laplacian for diffusion.
Stream function: Jacobi iteration for -lap(psi) = w (nit sweeps per step, warm-started)."""
import torch, math
from ns2d import forcing

def roll(a, sx, sy): return torch.roll(a, shifts=(sx, sy), dims=(-2, -1))

class FD:
    def __init__(self, s, nu, dt, nit, device, dtype=torch.float32):
        self.s, self.nu, self.dt, self.nit = s, nu, dt, nit
        self.dx = 1.0 / s; self.f = forcing(s, device).to(dtype); self.dtype = dtype
    def run(self, w, T, record=1.0):
        w = w.to(self.dtype); psi = torch.zeros_like(w); dx, dt, nu = self.dx, self.dt, self.nu
        steps = round(T / dt); every = round(record / dt); out = []
        for n in range(1, steps + 1):
            for _ in range(self.nit):                                   # Jacobi sweeps
                psi = 0.25 * (roll(psi, 1, 0) + roll(psi, -1, 0) + roll(psi, 0, 1) + roll(psi, 0, -1) + dx * dx * w)
            u = (roll(psi, 0, -1) - roll(psi, 0, 1)) / (2 * dx)          # u =  dpsi/dy (axis -1 is y)
            v = -(roll(psi, -1, 0) - roll(psi, 1, 0)) / (2 * dx)         # v = -dpsi/dx (axis -2 is x)
            wx_b = (w - roll(w, 1, 0)) / dx; wx_f = (roll(w, -1, 0) - w) / dx
            wy_b = (w - roll(w, 0, 1)) / dx; wy_f = (roll(w, 0, -1) - w) / dx
            adv = torch.where(u > 0, u * wx_b, u * wx_f) + torch.where(v > 0, v * wy_b, v * wy_f)
            lap = (roll(w, 1, 0) + roll(w, -1, 0) + roll(w, 0, 1) + roll(w, 0, -1) - 4 * w) / (dx * dx)
            w = w + dt * (-adv + nu * lap + self.f)
            if n % every == 0: out.append(w)
        return torch.stack(out, 1)
