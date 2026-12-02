"""
Plot rollouts of a saved checkpoint WHILE a run is still training (read-only: loads weights, never trains).

train_coupled.py overwrites best_safe_control_net.pth every time a new best safe epoch appears, so this shows the
current best-safe network. Rolls out the first few fixed evaluation starts with the same DYS filter and, with --raw,
also without the filter (to show what the filter is doing). Writes PNGs next to the weights and prints a short summary.

Usage (repo root, server env), e.g. while the swap run trains:
    python coupled_double_integrator/plot_checkpoint.py --run_dir coupled_double_integrator/runs/N3_d0.7_jfb_swap170_seed0 --raw
Other weights: --weights best_control_net.pth   (best by training cost, not necessarily safe)
"""
import os
import sys
import json
import math
import time
import shutil
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import torch
from double_integrator_coupled import CoupledDoubleIntegrators, plot_rollout, device
from utils import DYSProjector, ControlNet

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True)
ap.add_argument("--weights", default="best_safe_control_net.pth")
ap.add_argument("--dt", type=float, default=0.2)
ap.add_argument("--n_eval", type=int, default=64, help="starts used for the summary numbers")
ap.add_argument("--n_plots", type=int, default=3, help="how many of those starts to plot")
ap.add_argument("--eval_seed", type=int, default=12345)
ap.add_argument("--raw", action="store_true", help="also roll out the same network with NO safety filter")
a = ap.parse_args()

cfg = json.load(open(os.path.join(a.run_dir, "args.json")))
wpath = os.path.join(a.run_dir, a.weights)
tmp = os.path.join(a.run_dir, "_plot_tmp_" + a.weights)
shutil.copyfile(wpath, tmp)                                # copy first: the training run may be rewriting the file
age_min = (time.time() - os.path.getmtime(wpath)) / 60.0

prob = CoupledDoubleIntegrators(n_agent=cfg["n_agent"], d=cfg["d"], gamma=cfg["gamma"], z0_std=cfg["z0_std"],
                                vel_weight=cfg["vel_weight"], margin=cfg.get("margin", 0.0),
                                target_rot_deg=cfg.get("target_rot_deg"))
net = ControlNet(input_dim=prob.state_dim + 1, hidden_dim=cfg["hidden_dim"], output_dim=prob.control_dim,
                 n_blocks=cfg["n_blocks"]).to(device)
net.load_state_dict(torch.load(tmp, map_location=device))
net.eval()
os.remove(tmp)

g = torch.Generator().manual_seed(a.eval_seed)             # same recipe as evaluate_run.py
angles = -2 * math.pi * torch.arange(prob.n) / prob.n
z0 = torch.zeros(a.n_eval, prob.n, 4)
z0[:, :, 0] = prob.center[0].item() + prob.radius * torch.cos(angles)
z0[:, :, 1] = prob.center[1].item() + prob.radius * torch.sin(angles)
z0[:, :, :2] += prob.z0_std * torch.randn(a.n_eval, prob.n, 2, generator=g)
z0 = z0.reshape(a.n_eval, -1).to(device)
nt = int(round(cfg["T"] / a.dt))


class Identity(torch.nn.Module):
    def forward(self, u_nom, K, dvec, max_iter=None, tol=None):
        return u_nom, None, {"iters": 0, "final_residual": 0.0}


stem = os.path.splitext(a.weights)[0]
print(f"{a.weights}: last written {age_min:.1f} min ago")
for name, proj in [("filtered", DYSProjector(alpha=cfg["dys_alpha"], grad_mode="jfb").to(device))] + \
                  ([("raw", Identity())] if a.raw else []):
    with torch.no_grad():
        _, run_c, term_c, info = prob.compute_loss(lambda z, t: net(z, t), z0, nt, a.dt, proj, cfg["alpha_running"],
                                                   cfg["alpha_terminal_final"], max_iter=cfg["dys_max_iter"],
                                                   tol=cfg["dys_tol"], return_traj=True, track_sigma=False)
        traj = info["traj"]
        B = traj.shape[0]
        x = traj.reshape(B, prob.n, 4, -1)
        pos = x[:, :, :2]
        dist = (pos[:, prob.pair_i] - pos[:, prob.pair_j]).norm(dim=2)
        err = (pos[..., -1] - prob.p_target.view(1, -1, 2)).norm(dim=-1)
    print(f"{name:9s} (L, G) = ({float(run_c):.3g}, {float(term_c):.3g}) | min pair distance {float(dist.min()):.3f} | "
          f"rollouts at least d apart: {float((dist.amin(dim=(1, 2)) >= prob.d - 1e-9).float().mean()):.2f} | "
          f"final distance to own target: mean {float(err.mean()):.3f}, max {float(err.max()):.3f}")
    for k in range(min(a.n_plots, B)):
        path = os.path.join(a.run_dir, f"ckpt_{stem}_{name}_sample{k}.png")
        plot_rollout(prob, traj, path, sample=k, dt=a.dt)
print("PNGs written in", a.run_dir)
