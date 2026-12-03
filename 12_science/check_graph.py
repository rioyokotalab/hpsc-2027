"""Check the homework: GraphStepper must give the eager result and must not launch kernels one by one."""
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("hw", sys.argv[1] if len(sys.argv) > 1 else "70_graph.py")
hw = importlib.util.module_from_spec(spec); spec.loader.exec_module(hw)
from ns2d import grf, Spectral
dev = "cuda"; g = torch.Generator(device=dev).manual_seed(1); ok = True
for s, dt, B in ((64, 1e-3, 1), (32, 2e-2, 7)):
    sol = Spectral(s, 1e-3, dt, dev, torch.float32)
    w_h = torch.fft.rfft2(grf(B, s, g, dev).float())
    e, gr = hw.EagerStepper(sol, w_h), hw.GraphStepper(sol, w_h)
    for _ in range(200): e.step(); gr.step()
    rel = ((gr.state() - e.state()).abs().max() / e.state().abs().max()).item()
    from torch.profiler import profile, ProfilerActivity
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(10): gr.step()
        torch.cuda.synchronize()
    names = [ev.name for ev in prof.events()]
    launches = sum(1 for n in names if "LaunchKernel" in n) / 10
    good = rel < 1e-5 and launches < 3
    ok &= good
    print(f"s {s} flows {B}: max rel. difference {rel:.2e} (need < 1e-5), kernel launches per step {launches:.0f} (need < 3): {'OK' if good else 'FAIL'}")
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
