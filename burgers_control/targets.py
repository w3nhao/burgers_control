"""Random targets that need no simulation and can be held exactly within the action bounds."""
import numpy as np
import torch
import torch.nn.functional as F

# Bound on every action coordinate. The environment clips to it.
ACTION_LIMIT = 10.0

# Largest forcing a random target may need to stay put. The gap to ACTION_LIMIT is left for feedback.
MAX_HOLDING_FORCE = 8.0
NUM_MODES = 8


def holding_force(target: torch.Tensor, viscosity: float) -> torch.Tensor:
    """Forcing that keeps ``target`` stationary under the env's spatial discretization."""
    h = 1.0 / (target.shape[-1] + 1)
    g = F.pad(target, (1, 1))
    transport = (g[..., 2:] ** 2 - g[..., :-2] ** 2) / (4 * h)
    diffusion = viscosity * (g[..., 2:] - 2 * g[..., 1:-1] + g[..., :-2]) / h ** 2
    return transport - diffusion


def sample_random_targets(rng: np.random.RandomState, num_targets: int, spatial_size: int,
                          viscosity: float) -> torch.Tensor:
    """
    Sample targets g(x) = sum_{j=1..8} (z_j / j) sin(j pi x), z_j ~ N(0, 1), conditioned on
    max|holding_force(g)| <= MAX_HOLDING_FORCE.

    This is a truncated, rescaled Brownian bridge. It vanishes at both ends like every state of
    the system. The condition is enforced by rejection and does not look at the initial state.
    Every target is a steady state under an admissible constant action.

    Returns:
        torch.Tensor: float32 targets [num_targets, spatial_size] on the CPU
    """
    modes = np.arange(1, NUM_MODES + 1)
    x = np.arange(1, spatial_size + 1) / (spatial_size + 1)
    basis = np.sin(np.pi * modes[:, None] * x) / modes[:, None]
    accepted, remaining = [], num_targets
    for _ in range(1000):
        proposals = torch.from_numpy(rng.standard_normal((max(64, 4 * remaining), NUM_MODES)) @ basis)
        ok = holding_force(proposals, viscosity).abs().amax(dim=1) <= MAX_HOLDING_FORCE
        accepted.append(proposals[ok][:remaining])
        remaining -= len(accepted[-1])
        if remaining == 0:
            return torch.cat(accepted).to(torch.float32)
    raise RuntimeError(f"Almost no random target can be held at viscosity={viscosity}")
