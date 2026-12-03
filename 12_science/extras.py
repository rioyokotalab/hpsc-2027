"""Class-run extras: error growth from a small random change, time per step vs grid and batch (eager),
kernels per step, and one 5-point stencil update on a large grid against memory bandwidth."""
import json, time, torch, importlib.util
from ns2d import grf, Spectral
from fd2d import roll
dev = "cuda"; g = torch.Generator(device=dev).manual_seed(5)
print(json.dumps(dict(ev="device", name=torch.cuda.get_device_name(), torch=torch.__version__)), flush=True)
# 1) a random 1e-6 change of the initial field: how does the difference grow? (float64, 64^2, dt 1e-3, 16 flows)
w0 = grf(16, 64, g, dev); d = grf(16, 64, g, dev); d = d / d.flatten(1).norm(dim=1)[:, None, None] * w0.flatten(1).norm(dim=1)[:, None, None]
sol = Spectral(64, 1e-3, 1e-3, dev, torch.float64)
a = sol.run(w0, 50.0, 1.0); b = sol.run(w0 + 1e-6 * d, 50.0, 1.0)
gr = ((b - a).flatten(2).norm(dim=2) / a.flatten(2).norm(dim=2)).mean(0)
print(json.dumps(dict(ev="growth", curve=[float(f"{x:.4g}") for x in gr.tolist()])), flush=True)
# 2) time per step (eager), grid 32..256, batch 1 and 128 (float32); the CUDA Graph version is the homework
spec = importlib.util.spec_from_file_location("hw", "70_graph.py"); hw = importlib.util.module_from_spec(spec); spec.loader.exec_module(hw)
for s in (32, 64, 128, 256):
    for B in (1, 128):
        sol = Spectral(s, 1e-3, 1e-3, dev, torch.float32); w_h = torch.fft.rfft2(grf(B, s, g, dev).float())
        te = hw.time_per_step(hw.EagerStepper(sol, w_h))
        print(json.dumps(dict(ev="step", s=s, B=B, eager_ms=te * 1e3)), flush=True)
for B in (1, 128, 200):                                   # float64 at 64^2 (the training data's precision)
    sol = Spectral(64, 1e-3, 1e-3, dev, torch.float64); w_h = torch.fft.rfft2(grf(B, 64, g, dev))
    print(json.dumps(dict(ev="step64", s=64, B=B, eager_ms=hw.time_per_step(hw.EagerStepper(sol, w_h)) * 1e3)), flush=True)
# 3) kernels per step and GPU busy time (one 64^2 flow)
from torch.profiler import profile, ProfilerActivity
sol = Spectral(64, 1e-3, 1e-3, dev, torch.float32); st = hw.EagerStepper(sol, torch.fft.rfft2(grf(1, 64, g, dev).float()))
for _ in range(20): st.step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(100): st.step()
    torch.cuda.synchronize()
evs = prof.events()
k = [e for e in evs if e.device_type == torch.autograd.DeviceType.CUDA]
busy = sum(getattr(e, "device_time", getattr(e, "cuda_time", 0)) for e in k) / 100
launch = sum(1 for e in evs if "LaunchKernel" in e.name) / 100
kinds = {}
for e in k: kinds[e.name[:50]] = kinds.get(e.name[:50], 0) + 1
print(json.dumps(dict(ev="kernels", launches_per_step=launch, gpu_kernels_per_step=len(k) / 100, gpu_busy_us_per_step=busy,
                      kinds={n: c / 100 for n, c in sorted(kinds.items(), key=lambda x: -x[1])[:12]})), flush=True)
# 4) one 5-point stencil update on 8192^2 float32: bandwidth
s = 8192; w = torch.randn(s, s, device=dev); dx = 1.0 / s
def lap5(w): return (roll(w, 1, 0) + roll(w, -1, 0) + roll(w, 0, 1) + roll(w, 0, -1) - 4 * w) / (dx * dx)
for _ in range(3): lap5(w)
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(20): y = lap5(w)
torch.cuda.synchronize(); t = (time.perf_counter() - t0) / 20
print(json.dumps(dict(ev="stencil_torch", s=s, ms=t * 1e3, eff_GBps_8B_per_point=8 * s * s / t / 1e9)), flush=True)
