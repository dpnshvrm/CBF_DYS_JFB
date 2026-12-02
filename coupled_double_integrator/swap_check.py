"""
Pre-training check for a 'swap' version of the coupled experiment (no training, no network).

Each agent is driven toward its OWN target by a fixed PD law  u_i = kp (target_i - p_i) - kd v_i.
Target_i = centre + R (cos(theta_i + rot), sin(theta_i + rot)), where theta_i is agent i's start angle.
rot = 180 deg is the antipodal swap (all straight paths cross at the centre). rot < 180 breaks the symmetry.

The rollout is the repo's CoupledDoubleIntegrators.compute_loss (same constraints, same DYS filter, same RK4
steps), run twice on the same fixed starts: with the filter ('filtered') and with the filter replaced by the
identity ('raw'). Question answered: do the pair constraints become active in the middle of the run, how close
do the raw paths come, and does the filtered run get stuck before reaching the targets?

Usage (repo root, server env):
    python coupled_double_integrator/swap_check.py --rot_deg 180
    python coupled_double_integrator/swap_check.py --rot_deg 170
Writes swap_check_out/swap_rot<deg>.json and .png next to this file.
"""
import os
import sys
import json
import math
import argparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import torch
from double_integrator_coupled import CoupledDoubleIntegrators, device
from utils import DYSProjector

parser = argparse.ArgumentParser()
parser.add_argument("--n_agent", type=int, default=3)
parser.add_argument("--d", type=float, default=0.7)
parser.add_argument("--gamma", type=float, default=1.0)
parser.add_argument("--z0_std", type=float, default=5e-2)
parser.add_argument("--rot_deg", type=float, default=180.0, help="target = start angle + rot (180 = antipodal)")
parser.add_argument("--kp", type=float, default=1.0)
parser.add_argument("--kd", type=float, default=1.5)
parser.add_argument("--T", type=float, default=10.0)
parser.add_argument("--dts", default="0.2,0.02")
parser.add_argument("--n_eval", type=int, default=256)
parser.add_argument("--eval_seed", type=int, default=12345)
parser.add_argument("--dys_alpha", type=float, default=0.5)
parser.add_argument("--dys_max_iter", type=int, default=5000)
parser.add_argument("--dys_tol", type=float, default=5e-3)
parser.add_argument("--stuck_dist", type=float, default=0.3, help="final distance to own target above this ...")
parser.add_argument("--stuck_speed", type=float, default=0.05, help="... and final speed below this = stuck")
args = parser.parse_args()
dts = [float(s) for s in args.dts.split(",")]


class SwapProblem(CoupledDoubleIntegrators):
    """Same constraints and dynamics; each agent has its own target (rotated start angle)."""

    def __init__(self, rot_deg, **kw):
        super().__init__(**kw)
        angles = -2 * math.pi * torch.arange(self.n, device=device) / self.n + math.radians(rot_deg)
        tx = self.center[0] + self.radius * torch.cos(angles)
        ty = self.center[1] + self.radius * torch.sin(angles)
        self.p_target = torch.stack([tx, ty], dim=-1)          # (N, 2); terminal_cost broadcasts via unsqueeze(0)


def fixed_initial_states(prob, n, seed):
    g = torch.Generator().manual_seed(seed)                    # same recipe as evaluate_run.py
    angles = -2 * math.pi * torch.arange(prob.n) / prob.n
    z0 = torch.zeros(n, prob.n, 4)
    z0[:, :, 0] = prob.center[0].item() + prob.radius * torch.cos(angles)
    z0[:, :, 1] = prob.center[1].item() + prob.radius * torch.sin(angles)
    z0[:, :, :2] += prob.z0_std * torch.randn(n, prob.n, 2, generator=g)
    return z0.reshape(n, -1).to(device)


class Identity(torch.nn.Module):
    """'No filter': hands back the nominal control (compute_loss expects (u, _, info))."""

    def forward(self, u_nom, K, dvec, max_iter=None, tol=None):
        return u_nom, None, {"iters": 0, "final_residual": 0.0}


prob = SwapProblem(args.rot_deg, n_agent=args.n_agent, d=args.d, gamma=args.gamma, z0_std=args.z0_std)
z0 = fixed_initial_states(prob, args.n_eval, args.eval_seed)
target = prob.p_target.view(1, prob.n, 2)


def pd_control(z, t):
    pos, vel = prob.split_state(z)
    return (args.kp * (target - pos) - args.kd * vel).reshape(z.shape[0], -1)


def run(proj, dt):
    nt = int(round(args.T / dt))
    with torch.no_grad():
        _, run_c, term_c, info = prob.compute_loss(pd_control, z0, nt, dt, proj, 1.0, 1.0,
                                                   max_iter=args.dys_max_iter, tol=args.dys_tol,
                                                   return_traj=True, track_sigma=False)
        traj = info["traj"]                                                  # (B, 4N, nt+1)
        B = traj.shape[0]
        x = traj.reshape(B, prob.n, 4, -1)
        pos, vel = x[:, :, :2], x[:, :, 2:]
        dist = (pos[:, prob.pair_i] - pos[:, prob.pair_j]).norm(dim=2)       # (B, c, nt+1)
        min_dist = dist.amin(dim=(1, 2))
        err = (pos[..., -1] - target).norm(dim=-1)                           # (B, N) final distance to own target
        speed = vel[..., -1].norm(dim=-1)                                    # (B, N)
        stuck = ((err > args.stuck_dist) & (speed < args.stuck_speed)).any(dim=1)
        af = info["active_frac"]                                             # (nt,) fraction of rollouts needing a correction
        act = (af > 0.5).nonzero().flatten()
    out = dict(
        running_cost=float(run_c), terminal_cost=float(term_c),
        min_pair_distance=float(min_dist.min()), median_min_pair_distance=float(min_dist.median()),
        safe_rollout_fraction=float((min_dist >= prob.d - 1e-9).float().mean()),
        final_dist_to_target_mean=float(err.mean()), final_dist_to_target_max=float(err.max()),
        stuck_rollout_fraction=float(stuck.float().mean()),
        steps_with_correction_fraction=float((af > 0).float().mean()),
        mean_active_fraction=float(af.mean()),
        time_window_majority_active=(None if act.numel() == 0 else [float(act.min()) * dt, float(act.max() + 1) * dt]),
        filter_residual_max=float(info["resid"].max()), dys_iters_max=int(info["iters"].max()))
    return out, traj


def plot(traj_f, traj_r, dt, path):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    cols = plt.cm.tab10(np.arange(prob.n) % 10)
    tg = prob.p_target.cpu().numpy()
    for k, (name, tr) in enumerate([("raw PD (no filter)", traj_r), ("filtered", traj_f)]):
        x = tr[0].cpu().numpy().reshape(prob.n, 4, -1)
        for a in range(prob.n):
            ax[k].plot(x[a, 0], x[a, 1], color=cols[a]); ax[k].plot(x[a, 0, 0], x[a, 1, 0], "o", color=cols[a])
            ax[k].plot(tg[a, 0], tg[a, 1], "*", color=cols[a], ms=13)
        ax[k].set_aspect("equal"); ax[k].set_title(f"{name}, sample 0 (o start, * target)")
    tt = np.arange(traj_f.shape[-1]) * dt
    I, J = prob.pair_i.cpu().numpy(), prob.pair_j.cpu().numpy()
    for name, tr, ls in [("raw", traj_r, ":"), ("filtered", traj_f, "-")]:
        x = tr[0].cpu().numpy().reshape(prob.n, 4, -1)
        for k in range(prob.n_pair):
            ax[2].plot(tt, np.linalg.norm(x[I[k], :2] - x[J[k], :2], axis=0), ls=ls, color=cols[k], label=f"{name} {I[k]+1}-{J[k]+1}")
    ax[2].axhline(prob.d, color="k", ls="--"); ax[2].set_xlabel("t"); ax[2].set_title("pair distances"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


os.makedirs(os.path.join(_HERE, "swap_check_out"), exist_ok=True)
proj = DYSProjector(alpha=args.dys_alpha, grad_mode="jfb").to(device)
results = {}
for dt in dts:
    f, traj_f = run(proj, dt)
    r, traj_r = run(Identity(), dt)
    results[f"{dt:g}"] = dict(filtered=f, raw=r)
    print(f"\n=== rot {args.rot_deg:g} deg, dt {dt:g}, {args.n_eval} fixed starts, PD kp={args.kp} kd={args.kd} ===")
    for name, v in (("raw", r), ("filtered", f)):
        print(f"{name:9s} min pair dist {v['min_pair_distance']:.3f} (median of per-rollout min {v['median_min_pair_distance']:.3f}) | "
              f"safe rollouts {v['safe_rollout_fraction']:.3f} | final dist to own target mean {v['final_dist_to_target_mean']:.3f} "
              f"max {v['final_dist_to_target_max']:.3f} | stuck {v['stuck_rollout_fraction']:.3f} | (L, G) ({v['running_cost']:.3g}, {v['terminal_cost']:.3g})")
    print(f"filter active in {f['steps_with_correction_fraction']:.2f} of the steps (mean fraction of rollouts corrected "
          f"{f['mean_active_fraction']:.2f}); majority-active window {f['time_window_majority_active']}; "
          f"max DYS residual {f['filter_residual_max']:.2e}, max iterations {f['dys_iters_max']}")
    plot(traj_f, traj_r, dt, os.path.join(_HERE, "swap_check_out", f"swap_rot{args.rot_deg:g}_dt{dt:g}.png"))
with open(os.path.join(_HERE, "swap_check_out", f"swap_rot{args.rot_deg:g}.json"), "w") as fh:
    json.dump(dict(args=vars(args), results=results), fh, indent=2)
print("\nwritten to", os.path.join(_HERE, "swap_check_out"))
