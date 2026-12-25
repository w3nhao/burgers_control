"""Reference controllers for the reach-and-hold task."""
import torch

from burgers_control.targets import ACTION_LIMIT, holding_force


def make_feedback_policy(env_kwargs):
    """
    Model-based feedback: the holding force of the target plus a proportional correction.

    It knows the equation but is not time-optimal. Its success shows that a task is solvable.
    Its failure shows nothing.
    """
    gain = env_kwargs["num_time_points"] / env_kwargs["sim_time"]

    def policy(obs):
        state, target = obs.chunk(2, dim=-1)
        action = holding_force(target, env_kwargs["viscosity"]) + gain * (target - state)
        return action.clamp(-ACTION_LIMIT, ACTION_LIMIT)

    return policy


def zero_policy(obs):
    """No control."""
    return torch.zeros_like(obs.chunk(2, dim=-1)[0])
