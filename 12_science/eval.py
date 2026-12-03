"""Is the FNO faster than the solver? Both start from the vorticity at t = 0 and predict t = 1..T.
Error: for each flow, one relative L2 norm over the whole space-time block t = 1..T against the same data (float64
solver, 64 x 64), averaged over the flows; solver outputs on coarser grids are resampled spectrally to 64 x 64 first.
Times: this GPU, float32, eager PyTorch; "batch" = all flows at once."""
import argparse, json, time, torch
from fno import FNO2d, rollout, rel_l2
from ns2d import Spectral, resample
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="test.pt"); ap.add_argument("--model", default="fno_ns.pt")
ap.add_argument("--ntest", type=int, default=200); ap.add_argument("--nu", type=float, default=1e-3)
ap.add_argument("--settings", default="64:1e-3,32:5e-3,32:1e-2,32:2e-2,32:2.5e-2,24:2e-2,24:2.5e-2,16:2e-2,16:2.5e-2,32:5e-2,16:5e-2")
a = ap.parse_args(); dev = "cuda"
u = torch.load(a.data)["u"][-a.ntest:].to(dev)            # (n, s, s, T+1): t = 0..T
truth = u[..., 1:]; T = truth.shape[-1]; S = u.shape[1]
print(json.dumps(dict(ev="setup", gpu=torch.cuda.get_device_name(), data=a.data, flows=len(u), grid=S, T=T)), flush=True)
def timed(f, reps=3):
    f(); torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return r, sorted(ts)[len(ts) // 2]
model = FNO2d(t_in=1).to(dev); model.load_state_dict(torch.load(a.model, map_location=dev)); model.eval()
with torch.no_grad():
    p, t_all = timed(lambda: rollout(model, u[..., :1], T))
    _, t_one = timed(lambda: rollout(model, u[:1, ..., :1], T), reps=5)
e = rel_l2(p, truth)
drift = (p.mean(dim=(1, 2)).abs() / truth.std(dim=(1, 2))).max().item()      # the true mean vorticity is 0
print(json.dumps(dict(ev="fno", err=e.mean().item(), err_per_t=[round(rel_l2(p[..., k], truth[..., k]).mean().item(), 5) for k in range(T)],
                      mean_drift=drift, s_per_flow_batch=t_all / len(u), s_one_flow=t_one)), flush=True)
for st in (a.settings.split(",") if a.settings else []):
    s, dt = int(st.split(":")[0]), float(st.split(":")[1])
    sol = Spectral(s, a.nu, dt, dev, torch.float32)
    w0 = resample(u[..., 0], s)
    o, t_all = timed(lambda: sol.run(w0, float(T), 1.0), reps=1)
    o = resample(o, S).permute(0, 2, 3, 1)
    _, t1 = timed(lambda: sol.run(w0[:1], 1.0, 1.0), reps=3)          # one flow, one time unit; x T
    print(json.dumps(dict(ev="solver", s=s, dt=dt, err=rel_l2(o, truth).mean().item(), s_per_flow_batch=t_all / len(u),
                          s_one_flow=T * t1, finite=bool(torch.isfinite(o).all()))), flush=True)
