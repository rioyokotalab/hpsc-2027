"""Train FNO-2D on 2-D NS (Li et al. 2021 data set-up): vorticity at t = 0 in, t = 1..50 out, autoregressive
(the vorticity equation is first order in time, so one snapshot determines the future)."""
import argparse, time, json, torch
from fno import FNO2d, rollout, rel_l2
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ns_nu1e-3.pt"); ap.add_argument("--ntrain", type=int, default=1000)
ap.add_argument("--ntest", type=int, default=200); ap.add_argument("--epochs", type=int, default=500)
ap.add_argument("--batch", type=int, default=20); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", default="fno_ns.pt")
a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0)
u = torch.load(a.data)["u"]                                       # (n, 64, 64, 51): t = 0..50
tr, te = u[: a.ntrain].to(dev), u[-a.ntest:].to(dev)
model = FNO2d(t_in=1).to(dev); NT = u.shape[-1] - 1
print(json.dumps(dict(ev="model", params=sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()))), flush=True)
opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, a.epochs // 5), gamma=0.5)
t0 = time.perf_counter()
for ep in range(1, a.epochs + 1):
    model.train(); perm = torch.randperm(a.ntrain, device=dev); tot = 0.0
    for i in range(0, a.ntrain, a.batch):
        b = tr[perm[i:i + a.batch]]
        pred = rollout(model, b[..., :1], NT)
        loss = sum(rel_l2(pred[..., t], b[..., 1 + t]).sum() for t in range(NT))
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    sched.step()
    if ep % 10 == 0 or ep == 1:
        model.eval()
        with torch.no_grad():
            p = torch.cat([rollout(model, te[i:i + 50, ..., :1], NT) for i in range(0, a.ntest, 50)])
            err = rel_l2(p, te[..., 1:]).mean().item()
        torch.cuda.synchronize()
        print(json.dumps(dict(ev="epoch", epoch=ep, train=tot / a.ntrain / NT, test=err, seconds=time.perf_counter() - t0)), flush=True)
torch.save(model.state_dict(), a.out)
print(json.dumps(dict(ev="trained", seconds=time.perf_counter() - t0)), flush=True)
