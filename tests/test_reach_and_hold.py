import os

os.environ.setdefault("DISABLE_TORCH_COMPILE", "true")

import gymnasium as gym
import numpy as np
import pytest
import torch

import burgers_control.burgers_onthefly_env as env_module
from burgers_control import get_checkpoint_env_kwargs, get_environment_kwargs, list_registered_environments
from burgers_control import make_burgers_vec_env
from burgers_control.baselines import make_feedback_policy, zero_policy
from burgers_control.burgers.time_plan import time_plan
from burgers_control.eval_on_env import evaluate
from burgers_control.targets import MAX_HOLDING_FORCE, holding_force, sample_random_targets


def small(**overrides):
    return {**get_environment_kwargs("BurgersVec-debug"), **overrides}


def test_registered_tasks():
    assert list_registered_environments() == ["BurgersRandom-v0", "BurgersVec-debug", "BurgersVec-v0"]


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


def test_multiscale_reward_has_a_signal_far_from_the_target():
    rewards = {}
    for reward_type in ("exp_scaled_mse", "multiscale_exp"):
        env = make_burgers_vec_env(num_envs=8, **small(target_type="random", reward_type=reward_type))
        env.reset(seed=0)
        rewards[reward_type], _, _, info = env.step(np.zeros((8, 64), np.float32))[1:]
        mse = info["error"]
    np.testing.assert_allclose(rewards["multiscale_exp"],
                               np.mean([np.exp(-s * mse) for s in (10, 100, 1000)], axis=0), rtol=1e-4)
    assert rewards["multiscale_exp"].max() > 1e-3


def test_checkpoint_env_kwargs():
    saved = {"metadata": {"env_kwargs": {"sim_time": 0.5}, "args": {"env_id": "BurgersVec-v0"}}}
    assert get_checkpoint_env_kwargs(saved) == {"sim_time": 0.5}
    legacy = {"metadata": {"args": {"env_id": "BurgersVec-v0"}}}
    assert get_checkpoint_env_kwargs(legacy) == get_environment_kwargs("BurgersVec-v0")
    with pytest.raises(ValueError):
        get_checkpoint_env_kwargs({"metadata": {}})


def test_random_targets_are_holdable_and_reproducible():
    draw = lambda seed: sample_random_targets(np.random.RandomState(seed), 500, 128, 0.01)
    targets = draw(0)
    assert targets.shape == (500, 128) and targets.dtype == torch.float32
    assert holding_force(targets, 0.01).abs().max() < MAX_HOLDING_FORCE + 1e-2
    assert torch.equal(targets, draw(0)) and not torch.equal(targets, draw(1))


def test_random_target_stays_put_under_its_holding_force():
    env = make_burgers_vec_env(num_envs=8, **small(target_type="random"))
    _, info = env.reset(seed=0)
    env.current_state = env.target_state.clone()
    action = holding_force(torch.tensor(info["target_state"]), 0.01).numpy()
    for _ in range(5):
        error = env.step(action)[-1]["error"]
        assert error.max() < 1e-9


@pytest.mark.parametrize("target_type", ["random", "simulated"])
def test_partial_reset_leaves_other_envs_alone(target_type):
    env = make_burgers_vec_env(num_envs=4, **small(target_type=target_type))
    env.reset(seed=0)
    env.step(np.ones((4, 64), np.float32))
    state, target = env.current_state.clone(), env.target_state.clone()
    env.reset(mask=np.array([True, False, True, False]))
    for i, changed in enumerate([True, False, True, False]):
        assert torch.equal(env.target_state[i], target[i]) != changed
        assert torch.equal(env.current_state[i], state[i]) != changed
    np.testing.assert_array_equal(env.current_time, [0, 1, 0, 1])


@pytest.mark.parametrize("env_id", ["BurgersRandom-v0", "BurgersVec-v0"])
def test_reference_controllers_on_the_tasks(env_id):
    kwargs = get_environment_kwargs(env_id)
    feedback = evaluate(make_feedback_policy(kwargs), kwargs, num_episodes=64)
    zero = evaluate(zero_policy, kwargs, num_episodes=64)
    assert feedback["return_mean"] > 6.5 and feedback["final_success"] > 0.9
    assert zero["return_mean"] < 0.5 and zero["final_success"] < 0.1
    assert feedback["action_clip_frac"] == 0
