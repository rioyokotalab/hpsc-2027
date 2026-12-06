# Lecture 12: AI for Science

Is a neural surrogate really faster than the solver, and can we trust it? We rebuild the 2-D Navier–Stokes
experiment of Li et al. (Fourier Neural Operator, ICLR 2021) on one GPU: a pseudo-spectral solver for the vorticity
equation on the periodic unit square (viscosity 10⁻³, Li et al.'s forcing and random initial fields), 1,200 flows
from t = 0 to 50 as training data, and an FNO that predicts the vorticity one time unit ahead from one snapshot,
rolled out 50 times. Then both are timed and scored on the same 200 test flows.

The Python programs use the environment of Lecture 3 (`~/hpsc-venv`, see `../03_python/README.md`).

## Run

```
cd 12_science
python 00_burgers1d.py              # step 4 of the 12 steps (any computer, needs matplotlib)
qsub -g <group> job.sh              # hands-on: one GPU job, about 1 min
python check_graph.py my_graph.py   # homework checker (GPU; run it in a job)
```

| File | What it is |
| --- | --- |
| `00_burgers1d.py` | 1-D Burgers' equation with finite differences (Barba's step 4, Lecture 13 of HPSC 2026) |
| `ns2d.py` | the Fourier (pseudo-spectral) solver: Gaussian random initial fields, forcing, Crank–Nicolson for viscosity, 2/3 dealiasing; spectral resampling between grids |
| `fd2d.py` | the same flow the 12-steps way: upwind convection, 5-point Laplacian, Jacobi iteration for the stream function |
| `fno.py` | FNO-2D: lift, 4 Fourier layers (24 × 12 lowest modes, 20 channels), projection; `rollout()` feeds predictions back |
| `gen.py` | generates flows (float64) and saves them at 64 × 64, t = 0..T |
| `train.py` | trains the FNO (500 epochs, 1,000 training + 200 validation flows) |
| `eval.py` | the FNO and 11 solver settings (grid, Δt) on the same flows: error (relative L2 over t = 1..T, per flow, averaged) and time per flow, one flow alone and all at once |
| `extras.py` | time per step vs grid and batch, kernels per step (profiler), error growth from a small change |
| `fno_ns.pt` | the trained FNO of the class run (TSUBAME4.0 H100, job 9694118: data 62 s, training 1.9 h) |
| `job.sh` | hands-on: 200 test flows (seed 21) + `eval.py` |
| `job_output_example.txt` | output of `job.sh` on a TSUBAME4.0 H100 (job 9698448, about 1 min) |
| `70_graph.py`, `check_graph.py`, `hw_job.sh` | homework: capture one solver step in a CUDA Graph, its checker, and the job that runs both |

## Homework

The Fourier solver launches 30 kernels per time step; for one small flow the GPU mostly waits. Copy `70_graph.py`
to `my_graph.py` and complete `GraphStepper`: capture one step (`EagerStepper.f`) in a `torch.cuda.CUDAGraph` and replay it. `python
check_graph.py my_graph.py` checks that 200 steps give the eager result and that no kernels are launched one by one
(the template fails). Then run `python my_graph.py` in a job for the time per step, eager vs graph, for 1 and 200
flows, and in `homework.md` redo the equal-accuracy comparison of the lecture with your graph solver. Last, capture
the FNO's rollout in a graph as well and compare again: does the ordering change? Commit `my_graph.py` and
`homework.md`, then push to your fork.
