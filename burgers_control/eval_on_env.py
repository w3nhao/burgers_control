#!/usr/bin/env python3
"""
Evaluate a policy on the reach-and-hold task: how fast it reaches the target and how well it stays.

All policies run on the same seeded set of tasks. Without --checkpoint_path only the
reference controllers are evaluated.

Usage:
    python -m burgers_control.eval_on_env --checkpoint_path checkpoints/run_name/agent_final.pt
    python -m burgers_control.eval_on_env --env_id BurgersRandom-v0
"""
import argparse
import json

import numpy as np
import torch

from burgers_control.baselines import make_feedback_policy, zero_policy
from burgers_control.burgers_onthefly_env import make_burgers_vec_env
from burgers_control.register import get_checkpoint_env_kwargs, get_environment_kwargs
from burgers_control.targets import ACTION_LIMIT, holding_force


SCORE_SCALE = 1000.0


def evaluate(policy, env_kwargs, num_episodes=512, seed=0, device="cpu", threshold=1e-3):
    """
    Run one episode on each of ``num_episodes`` tasks drawn with ``seed``.

    A step is "on target" when its MSE is below ``threshold``.

    Returns:
        dict with
        return_mean, return_sem: sum over steps of exp(-SCORE_SCALE * MSE), whatever reward the
            task uses for training
        reached: fraction of episodes on target at least once
        first_hit_step: median 1-based step of the first hit, over episodes that reached
        first_hit_counts: number of episodes whose first hit is at step 1, 2, ...
        held: fraction of episodes that reach the target and never leave it afterwards
        hold_mse: mean MSE from the first hit to the end, over episodes that reached
        final_success: fraction on target at the last step
        final_mse_mean, final_mse_median, final_mse_p90
        action_sq: mean squared applied action (reported only, not rewarded)
        action_clip_frac: fraction of action coordinates the env had to clip
        exactly_holdable: fraction of targets that can be kept exactly stationary within the
            action bounds; staying within ``threshold`` of a target can be possible without it
    """
    env = make_burgers_vec_env(num_envs=num_episodes, **env_kwargs)
    env.set_device(torch.device(device))
    obs, info = env.reset(seed=seed)
    force = holding_force(torch.as_tensor(info["target_state"]), env_kwargs["viscosity"])

    errors, energy, clipped = [], [], []
    for _ in range(env_kwargs["num_time_points"]):
        with torch.no_grad():
            action = policy(torch.as_tensor(obs, dtype=torch.float32, device=device))
        clipped.append((action.abs() > ACTION_LIMIT).float().mean().item())
        energy.append(action.clamp(-ACTION_LIMIT, ACTION_LIMIT).square().mean().item())
        obs, _, _, _, info = env.step(action.cpu().numpy())
        errors.append(info["error"])

    errors = np.stack(errors)  # [steps, episodes]
    returns = np.exp(-SCORE_SCALE * errors).sum(axis=0)
    hit = errors < threshold
    reached = hit.any(axis=0)
    first = hit.argmax(axis=0)
    after_hit = np.arange(len(errors))[:, None] >= first
    hold = (errors * after_hit).sum(axis=0) / after_hit.sum(axis=0)
    final = errors[-1]
    return {
        "return_mean": float(returns.mean()),
        "return_sem": float(returns.std() / np.sqrt(num_episodes)),
        "reached": float(reached.mean()),
        "first_hit_step": float(np.median(first[reached]) + 1) if reached.any() else None,
        "first_hit_counts": np.bincount(first[reached], minlength=len(errors)).tolist(),
        "held": float((reached & (hit | ~after_hit).all(axis=0)).mean()),
        "hold_mse": float(hold[reached].mean()) if reached.any() else None,
        "final_success": float(hit[-1].mean()),
        "final_mse_mean": float(final.mean()),
        "final_mse_median": float(np.median(final)),
        "final_mse_p90": float(np.quantile(final, 0.9)),
        "action_sq": float(np.mean(energy)),
        "action_clip_frac": float(np.mean(clipped)),
        "exactly_holdable": float((force.abs().amax(dim=1) <= ACTION_LIMIT).float().mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--env_id", type=str, default=None,
                        help="Task to evaluate on (default: the task of the checkpoint, else BurgersRandom-v0)")
    parser.add_argument("--device", type=str, default="auto", help="cuda:0, cpu, or auto")
    parser.add_argument("--num_episodes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    policies = {}
    if args.checkpoint_path:
        from burgers_control.ppo import load_saved_agent

        agent, metadata = load_saved_agent(args.checkpoint_path, device=torch.device(device))
        agent.eval()
        env_kwargs = get_environment_kwargs(args.env_id) if args.env_id else get_checkpoint_env_kwargs(metadata)
        std = agent.actor_logstd.detach().exp()
        policies["agent (mean action)"] = agent.actor_mean
        policies["agent (sampled action)"] = lambda obs: agent.actor_mean(obs) + std * torch.randn(
            len(obs), std.shape[-1], device=obs.device)
    else:
        env_kwargs = get_environment_kwargs(args.env_id or "BurgersRandom-v0")
    policies["model-based feedback"] = make_feedback_policy(env_kwargs)
    policies["zero action"] = zero_policy

    for name, policy in policies.items():
        result = evaluate(policy, env_kwargs, args.num_episodes, args.seed, device)
        print(name, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
