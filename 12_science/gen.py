"""Generate N trajectories of 2-D NS vorticity (T = 50, one snapshot per time unit), saved at 64 x 64."""
import argparse, time, json, torch
from ns2d import grf, Spectral, downsample
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1200); ap.add_argument("--batch", type=int, default=100)
ap.add_argument("--s", type=int, default=64); ap.add_argument("--dt", type=float, default=1e-3)
ap.add_argument("--nu", type=float, default=1e-3); ap.add_argument("--T", type=float, default=50.0)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--fp64", type=int, default=1); ap.add_argument("--out_s", type=int, default=64); ap.add_argument("--out", default="data/ns_nu1e-3.pt")
a = ap.parse_args(); dev = "cuda"
g = torch.Generator(device=dev).manual_seed(a.seed)
outs = []; t0 = time.perf_counter()
for k in range(0, a.n, a.batch):
    w0 = grf(min(a.batch, a.n - k), a.s, g, dev)
    w = Spectral(a.s, a.nu, a.dt, dev, torch.float64 if a.fp64 else torch.float32).run(w0, a.T, 1.0)
    outs.append(torch.cat([downsample(w0, a.out_s)[:, None], downsample(w, a.out_s)], 1).float().cpu())
    torch.cuda.synchronize(); print(json.dumps(dict(ev="batch", done=k + len(w0), seconds=time.perf_counter() - t0)), flush=True)
u = torch.cat(outs).permute(0, 2, 3, 1).contiguous()          # (n, out_s, out_s, T+1), index 0 = t 0
torch.save(dict(u=u, args=vars(a)), a.out)
print(json.dumps(dict(ev="gen", seconds=time.perf_counter() - t0, shape=list(u.shape), args=vars(a))), flush=True)
