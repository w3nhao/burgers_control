import math
from typing import Tuple


def time_plan(sim_time: float, max_time_step: float, num_intervals: int) -> Tuple[int, float]:
    """
    Split ``sim_time`` into ``num_intervals`` equal control intervals of Euler substeps.

    Every simulator in this package (target generation, env.step, evaluation) must use this
    function, so that replaying the forcing that generated a target reaches that target.

    Returns:
        (substeps per interval, substep size). The substep size never exceeds
        ``max_time_step`` and ``num_intervals * substeps * step == sim_time``.
    """
    sim_time, max_time_step, num_intervals = float(sim_time), float(max_time_step), int(num_intervals)
    if not (sim_time > 0 and max_time_step > 0 and num_intervals > 0):
        raise ValueError("sim_time, max_time_step and num_intervals must be positive")
    ratio = sim_time / (num_intervals * max_time_step)
    # The tolerance absorbs float32 round-off in parameters read back from datasets.
    substeps = max(1, math.ceil(ratio * (1 - 1e-6)))
    return substeps, sim_time / (num_intervals * substeps)
