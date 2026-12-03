"""Homework: make the solver a strong baseline.
One time step of the Fourier solver launches many small kernels; for one 64 x 64 flow the GPU waits for
launches. Capture one step in a CUDA Graph and replay it.

Fill in GraphStepper.__init__ and GraphStepper.step. Do not change the arithmetic of the step.
Check:   python check_graph.py
Measure: python 70_graph.py   (prints time per step, eager vs graph, for 1 and 200 flows)
"""
import time, sys, torch
from ns2d import grf, Spectral

class EagerStepper:
    """Advance the Fourier coefficients w_h of a batch of flows by one time step (as Spectral.run)."""
    def __init__(self, sol, w_h):
        self.sol, self.w_h = sol, w_h.clone()
        self.a = 1 - 0.5 * sol.dt * sol.nu * sol.lap
        self.b = 1.0 / (1 + 0.5 * sol.dt * sol.nu * sol.lap)
    def f(self, w_h):
        sol, s = self.sol, self.sol.s
        psi_h = w_h * sol.inv_lap
        u = torch.fft.irfft2(sol.iky * psi_h, s=(s, s)); v = torch.fft.irfft2(-sol.ikx * psi_h, s=(s, s))
        wx = torch.fft.irfft2(sol.ikx * w_h, s=(s, s)); wy = torch.fft.irfft2(sol.iky * w_h, s=(s, s))
        F_h = torch.fft.rfft2(u * wx + v * wy) * sol.mask
        return (-sol.dt * F_h + sol.dt * sol.f_h + self.a * w_h) * self.b
    def step(self):
        self.w_h = self.f(self.w_h)
    def state(self):
        return self.w_h

class GraphStepper(EagerStepper):
    """Same step, captured once in a torch.cuda.CUDAGraph and replayed.
    Hints: keep the input in a static tensor; warm up on a side stream before capture;
    after replay, copy the graph's output back into the static input."""
    def __init__(self, sol, w_h):
        super().__init__(sol, w_h)
        # TODO: warm up, capture self.f on a static input, keep the output tensor
    def step(self):
        # TODO: replay the graph and move its output into the static input
        super().step()

def time_per_step(stepper, n=1000):
    for _ in range(20): stepper.step()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): stepper.step()
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / n

if __name__ == "__main__":
    dev = "cuda"; g = torch.Generator(device=dev).manual_seed(0)
    print(torch.cuda.get_device_name())
    for s, dt in ((64, 1e-3), (24, 2.5e-2), (16, 2.5e-2)):
        for B in (1, 200):
            sol = Spectral(s, 1e-3, dt, dev, torch.float32)
            w_h = torch.fft.rfft2(grf(B, s, g, dev).float())
            te = time_per_step(EagerStepper(sol, w_h)); tg = time_per_step(GraphStepper(sol, w_h))
            print(f"s {s:3d}  dt {dt:g}  flows {B:3d}  eager {te * 1e3:.3f} ms  graph {tg * 1e3:.3f} ms  ({te / tg:.1f}x)")
