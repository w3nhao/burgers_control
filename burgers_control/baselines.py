"""Reference controllers for the reach-and-hold task."""
import torch
import torch.nn.functional as F

from burgers_control.burgers_onthefly_env import ACTION_LIMIT


def holding_force(target: torch.Tensor, viscosity: float) -> torch.Tensor:
    """Forcing that keeps ``target`` stationary under the env's spatial discretization."""
    h = 1.0 / (target.shape[-1] + 1)
    g = F.pad(target, (1, 1))
    transport = (g[..., 2:] ** 2 - g[..., :-2] ** 2) / (4 * h)
    diffusion = viscosity * (g[..., 2:] - 2 * g[..., 1:-1] + g[..., :-2]) / h ** 2
    return transport - diffusion


def make_analytic_policy(env_kwargs):
    """Holding force plus proportional feedback that closes the gap in one control step."""
    gain = env_kwargs["num_time_points"] / env_kwargs["sim_time"]

    def policy(obs):
        state, target = obs.chunk(2, dim=-1)
        action = holding_force(target, env_kwargs["viscosity"]) + gain * (target - state)
        return action.clamp(-ACTION_LIMIT, ACTION_LIMIT)

    return policy


def zero_policy(obs):
    """No control."""
    return torch.zeros_like(obs.chunk(2, dim=-1)[0])
