"""Lecture 13: which gradient differs? Same weights, same batch, same dropout masks, two backward passes.
  python grads.py                  # default algorithms
  python grads.py --deterministic  # torch.use_deterministic_algorithms(True)
Prints, per parameter, whether the two gradients have identical bits, and the largest difference."""
import os, sys, json
det = "--deterministic" in sys.argv
if det:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import torch.nn.functional as F
from lm import V, T, LM, make_data

if det:
    torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
data, _ = make_data(2000)
model = LM().cuda()
xy = data[:64].cuda()
grads = []
for rep in range(2):
    torch.manual_seed(1)  # the same dropout masks in both passes
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(xy[:, :-1]).reshape(-1, V), xy[:, 1:].reshape(-1)).backward()
    grads.append({n: q.grad.clone() for n, q in model.named_parameters()})
for n, _ in model.named_parameters():
    a, b = grads[0][n], grads[1][n]
    same = torch.equal(a, b)
    print(json.dumps({"param": n, "shape": list(a.shape), "identical": same,
                      "max_diff": (a - b).abs().max().item(), "max_grad": a.abs().max().item()}))
