import os

os.environ.setdefault("DISABLE_TORCH_COMPILE", "true")

import gymnasium as gym
import numpy as np
import pytest
import torch

import burgers_control.burgers_onthefly_env as env_module
from burgers_control import get_checkpoint_env_kwargs, get_environment_kwargs, list_registered_environments
from burgers_control import make_burgers_vec_env
from burgers_control.baselines import make_analytic_policy, zero_policy
from burgers_control.burgers.time_plan import time_plan
from burgers_control.eval_on_env import evaluate


def small(**overrides):
    return {**get_environment_kwargs("BurgersVec-debug"), **overrides}


def test_registered_tasks():
    assert list_registered_environments() == ["BurgersVec-debug", "BurgersVec-v0"]


def test_energy_task_is_a_placeholder():
    with pytest.raises(NotImplementedError):
        gym.make("BurgersEnergy-v0")
    with pytest.raises(NotImplementedError):
        get_environment_kwargs("BurgersEnergy-v0")


@pytest.mark.parametrize("args, substeps", [
    ((1.0, 1e-4, 10), 1000), ((0.1, 1e-4, 10), 100), ((0.09, 1e-4, 10), 90),
    ((5e-4, 1e-4, 10), 1), ((1.0, float(np.float32(1e-4)), 10), 1000),
])
def test_time_plan(args, substeps):
    n, dt = time_plan(*args)
    assert n == substeps
    assert n * dt * args[2] == pytest.approx(args[0])


@pytest.mark.parametrize("sim_time", [0.1, 0.09, 0.10045, 5e-4])
def test_replaying_the_generating_forcing_reaches_the_target(monkeypatch, sim_time):
    captured = {}
    generate = env_module.make_initial_conditions_and_varying_forcing_terms

    def spy(*args, **kwargs):
        initial, captured["forcing"] = generate(*args, **kwargs)
        return initial, captured["forcing"]

    monkeypatch.setattr(env_module, "make_initial_conditions_and_varying_forcing_terms", spy)
    env = make_burgers_vec_env(num_envs=4, **small(sim_time=sim_time))
    env.reset(seed=0)
    forcing = captured["forcing"].numpy().copy()
    for t in range(forcing.shape[1]):
        info = env.step(forcing[:, t])[-1]
    assert info["error"].max() < 1e-10


def test_reset_seed_controls_the_task():
    envs = [make_burgers_vec_env(num_envs=3, **small()) for _ in range(3)]
    first, same, other = (e.reset(seed=s)[0] for e, s in zip(envs, (1, 1, 2)))
    np.testing.assert_array_equal(first, same)
    assert not np.allclose(first, other)


def test_actions_are_clipped():
    obs = []
    for value in (10.0, 1000.0):
        env = make_burgers_vec_env(num_envs=2, **small())
        env.reset(seed=0)
        obs.append(env.step(np.full((2, 64), value, np.float32))[0])
    np.testing.assert_array_equal(*obs)


def test_single_env_returns_its_own_terminal_state():
    env = gym.make("BurgersVec-debug")
    first, _ = env.reset(seed=0)
    for _ in range(5):
        obs, _, terminated, truncated, info = env.step(np.zeros(64, np.float32))
    assert terminated and not truncated
    np.testing.assert_array_equal(obs[64:], first[64:])
    assert np.mean((obs[:64] - obs[64:]) ** 2) == pytest.approx(info["error"], rel=1e-4)


def test_checkpoint_env_kwargs():
    saved = {"metadata": {"env_kwargs": {"sim_time": 0.5}, "args": {"env_id": "BurgersVec-v0"}}}
    assert get_checkpoint_env_kwargs(saved) == {"sim_time": 0.5}
    legacy = {"metadata": {"args": {"env_id": "BurgersVec-v0"}}}
    assert get_checkpoint_env_kwargs(legacy) == get_environment_kwargs("BurgersVec-v0")
    with pytest.raises(ValueError):
        get_checkpoint_env_kwargs({"metadata": {}})


def test_reference_controllers_on_the_benchmark_task():
    kwargs = get_environment_kwargs("BurgersVec-v0")
    analytic = evaluate(make_analytic_policy(kwargs), kwargs, num_episodes=64)
    zero = evaluate(zero_policy, kwargs, num_episodes=64)
    assert analytic["return_mean"] > 7 and analytic["final_success"] > 0.9
    assert zero["return_mean"] < 0.5 and zero["final_success"] < 0.1
    assert analytic["action_clip_frac"] == 0
