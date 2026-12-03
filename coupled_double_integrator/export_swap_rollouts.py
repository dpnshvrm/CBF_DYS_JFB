"""
Save rollouts of trained networks (and of a no-filter PD controller) to ONE small .npz file, so the paper figure can be
drawn anywhere without torch or checkpoints. Read-only: loads weights, never trains.

For every --run (label, run folder, weights file) the network is rolled out with the safety layer it was trained with
(DYS / CVXPY / DC3), on the same fixed starts as evaluate_run.py (256 starts, seed 12345, dt = 0.2 unless --dt).
Saved per method:  traj_<label>      (K, 4N, nt+1)  the first K starts (default 6), all agents' states over time
                   mind_<label>      (n_eval, nt+1) closest pair distance at each time for every start
                   cost_<label>      (L, G) averaged over the starts
Plus 'pd_raw': the same starts under a PD law u = kp (target - p) - kd v with NO safety layer (what the figure's
'no filter' panel shows). Also saved: targets (N, 2), d, dt.

Usage (repo root, server env), e.g.:
    python coupled_double_integrator/export_swap_rollouts.py \
        --run JFB   coupled_double_integrator/runs/N3_d0.7_jfb_swap170_seed0 best_safe_control_net.pth \
        --run CVXPY coupled_double_integrator/runs/N3_d0.7_cvxpy_hard_swap170_seed0 best_safe_control_net.pth \
        --run DC3   coupled_double_integrator/runs/N3_d0.7_dc3_t10_lr0.005_pen5_swap170_seed0 best_safe_control_net.pth
Writes coupled_double_integrator/swap_rollouts.npz.
"""
import os
import sys
import json
import math
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np
import torch
from double_integrator_coupled import CoupledDoubleIntegrators, device
from utils import DYSProjector, ControlNet

ap = argparse.ArgumentParser()
ap.add_argument("--run", nargs=3, action="append", metavar=("LABEL", "RUN_DIR", "WEIGHTS"), required=True)
ap.add_argument("--dt", type=float, default=0.2)
ap.add_argument("--n_eval", type=int, default=256)
ap.add_argument("--eval_seed", type=int, default=12345)
ap.add_argument("--n_traj", type=int, default=6, help="how many starts to save full trajectories for")
ap.add_argument("--kp", type=float, default=1.0)
ap.add_argument("--kd", type=float, default=1.5)
ap.add_argument("--out", default=os.path.join(_HERE, "swap_rollouts.npz"))
a = ap.parse_args()


def fixed_initial_states(prob, n, seed):
    g = torch.Generator().manual_seed(seed)                    # same recipe as evaluate_run.py
    angles = -2 * math.pi * torch.arange(prob.n) / prob.n
    z0 = torch.zeros(n, prob.n, 4)
    z0[:, :, 0] = prob.center[0].item() + prob.radius * torch.cos(angles)
    z0[:, :, 1] = prob.center[1].item() + prob.radius * torch.sin(angles)
    z0[:, :, :2] += prob.z0_std * torch.randn(n, prob.n, 2, generator=g)
    return z0.reshape(n, -1).to(device)


def build_projector(cfg, prob):
    kind = cfg.get("projector", "dys")
    if kind == "dys":
        return DYSProjector(alpha=cfg["dys_alpha"], grad_mode="jfb").to(device)
    if kind == "dc3":
        from dc3_projector import DC3Projector
        return DC3Projector(steps=cfg.get("dc3_steps", 10), lr=cfg.get("dc3_lr", 0.01),
                            momentum=cfg.get("dc3_momentum", 0.5)).to(device)
    from cvxpy_projector import CvxpyProjector
    return CvxpyProjector(prob.control_dim, prob.n_pair, slack=(kind == "cvxpy_slack"),
                          slack_penalty=cfg.get("slack_penalty", 1e4), eps=cfg.get("scs_eps", 1e-3),
                          max_iters=cfg.get("scs_max_iters", 1000)).to(device)


class Identity(torch.nn.Module):
    def forward(self, u_nom, K, dvec, max_iter=None, tol=None):
        return u_nom, None, {"iters": 0, "final_residual": 0.0}


def rollout(prob, u_fn, z0, proj, cfg, dt):
    nt = int(round(cfg["T"] / dt))
    with torch.no_grad():
        _, run_c, term_c, info = prob.compute_loss(u_fn, z0, nt, dt, proj, cfg["alpha_running"], cfg["alpha_terminal_final"],
                                                   max_iter=cfg["dys_max_iter"], tol=cfg["dys_tol"], return_traj=True,
                                                   track_sigma=False)
        traj = info["traj"]                                        # (B, 4N, nt+1)
        B = traj.shape[0]
        pos = traj.reshape(B, prob.n, 4, -1)[:, :, :2]
        dist = (pos[:, prob.pair_i] - pos[:, prob.pair_j]).norm(dim=2)   # (B, c, nt+1)
        mind = dist.amin(dim=1)                                    # (B, nt+1)
    return traj.cpu().numpy(), mind.cpu().numpy(), (float(run_c), float(term_c))


out = {}
first = True
for label, run_dir, weights in a.run:
    cfg = json.load(open(os.path.join(run_dir, "args.json")))
    prob = CoupledDoubleIntegrators(n_agent=cfg["n_agent"], d=cfg["d"], gamma=cfg["gamma"], z0_std=cfg["z0_std"],
                                    vel_weight=cfg["vel_weight"], margin=cfg.get("margin", 0.0),
                                    target_rot_deg=cfg.get("target_rot_deg"))
    net = ControlNet(input_dim=prob.state_dim + 1, hidden_dim=cfg["hidden_dim"], output_dim=prob.control_dim,
                     n_blocks=cfg["n_blocks"]).to(device)
    net.load_state_dict(torch.load(os.path.join(run_dir, weights), map_location=device))
    net.eval()
    z0 = fixed_initial_states(prob, a.n_eval, a.eval_seed)
    traj, mind, cost = rollout(prob, lambda z, t: net(z, t), z0, build_projector(cfg, prob), cfg, a.dt)
    out[f"traj_{label}"] = traj[:a.n_traj]
    out[f"mind_{label}"] = mind
    out[f"cost_{label}"] = np.array(cost)
    print(f"{label}: (L, G) = ({cost[0]:.3g}, {cost[1]:.3g}); closest distance over all starts {mind.min():.3f}; "
          f"starts staying >= d: {float((mind.min(axis=1) >= prob.d - 1e-9).mean()):.3f}", flush=True)
    if first:                                                      # no-filter PD controller on the same starts and targets
        target = prob.p_target.view(1, prob.n, 2)

        def pd(z, t):
            pos, vel = prob.split_state(z)
            return (a.kp * (target - pos) - a.kd * vel).reshape(z.shape[0], -1)

        traj, mind, cost = rollout(prob, pd, z0, Identity(), cfg, a.dt)
        out["traj_pd_raw"], out["mind_pd_raw"], out["cost_pd_raw"] = traj[:a.n_traj], mind, np.array(cost)
        out["targets"] = prob.p_target.cpu().numpy()
        out["d"] = np.array(prob.d)
        out["dt"] = np.array(a.dt)
        print(f"pd_raw (no filter): closest distance {mind.min():.3f}", flush=True)
        first = False

np.savez_compressed(a.out, **out)
print("saved", a.out, f"({os.path.getsize(a.out) / 1024:.0f} KB)")
