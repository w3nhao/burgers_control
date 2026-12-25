# Burgers Control: Reinforcement Learning for PDE Control

A Python package for controlling the 1D Burgers equation using Proximal Policy Optimization (PPO) with on-the-fly data generation and standard Gymnasium interfaces.

## Overview

`burgers_control` implements reinforcement learning agents to control the 1D Burgers equation:

```
u_t + 0.5*(u²)_x = ν*u_xx + f(x,t)
```

where:
- `u` is the solution
- `ν` is the viscosity (default: 0.01)
- `f(x,t)` represents control inputs/forcing terms

**Task.** Drive the state to a given target as fast as possible and hold it there. The policy observes the current state and the target. Each action is a forcing field held for one control step and clipped to [-10, 10] at every grid point. Policies are scored by the sum over 10 steps of `exp(-1000 * MSE)`, which is close to the number of steps spent on target. Control effort is reported but not rewarded or penalized.

There are two versions of the task. They share the equation, the initial states and the action bounds, and differ in the targets and the training reward.

- **`BurgersRandom-v0` (main).** Targets are random fields `g(x) = sum_{j=1..8} (z_j / j) sin(j pi x)` with `z_j ~ N(0, 1)`, kept only if holding them takes a forcing of at most 8 at every grid point. They vanish at the boundary, and each one is a steady state under an admissible constant action. Reaching them within the episode is not proven for every pair of initial state and target. The model-based feedback controller reached and held all 1024 sampled tasks. Drawing targets needs no simulation.
- **`BurgersVec-v0` (earlier).** Targets are the final states of simulated trajectories driven by random forcing. Every target is reachable by construction. About 97% can also be held exactly within the action bounds, and most of the rest can be held within the MSE < 1e-3 tolerance used for evaluation.

**Key Features:**
- ✅ **Standard Gymnasium Interface**: Compatible with `gym.make()` and ecosystem tools
- ✅ **High-Performance Vectorization**: Thousands of parallel environments with PyTorch
- ✅ **On-the-fly Data Generation**: No need for pre-generated datasets
- ✅ **Goal-Conditioned Control**: Flexible target specification
- ✅ **Multiple Reward Functions**: Various learning objectives

## Installation

### From Source (Development)

```bash
# Clone the repository
git clone https://github.com/w3nhao/burgers_control.git
cd burgers_control

# Install in development mode
pip install -e .
```

This installs the package and provides console scripts for easy usage.

### Dependencies

The package automatically installs required dependencies including:
- PyTorch (≥2.0)
- Gymnasium 
- Weights & Biases
- TensorDict

## Quick Start

### Standard Gymnasium Interface

```python
import gymnasium as gym
import burgers_control  # Triggers environment registration

# Create single environment (standard interface)
env = gym.make("BurgersRandom-v0")
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(action)

# List available environments
from burgers_control import list_registered_environments
print("Available environments:", list_registered_environments())
```

### High-Performance Vectorized Training

```python
from burgers_control import make_burgers_vec_env, get_environment_kwargs

# Use the benchmark preset
kwargs = get_environment_kwargs("BurgersRandom-v0")
vec_env = make_burgers_vec_env(num_envs=8192, **kwargs)

# Or override parameters
vec_env = make_burgers_vec_env(num_envs=1024, **{**kwargs, "spatial_size": 256})

# Use with your favorite RL library
obs, info = vec_env.reset(seed=0)  # the seed determines the tasks
obs, rewards, terminated, truncated, info = vec_env.step(actions)
```

### Console Scripts (Recommended)

```bash
# Train a PPO agent (same as: python -m burgers_control.ppo)
burgers-train --env_id BurgersRandom-v0 --num_envs 8192 --total_timesteps 100000000

# Evaluate a checkpoint next to the reference controllers
burgers-eval-env --checkpoint_path checkpoints/run_name/agent_final.pt

# Evaluate on a pre-generated test dataset
burgers-eval \
    --checkpoint_path checkpoints/run_name/agent_final.pt \
    --test_file_path /path/to/test/dataset \
    --num_trajectories 50
```

## Available Environments

| Environment ID | Spatial Size | Time Points | Sim Time | Use |
|---------------|--------------|-------------|----------|-----|
| `BurgersRandom-v0` | 128 | 10 | 1.0 | Main task, random targets |
| `BurgersVec-v0` | 128 | 10 | 1.0 | Earlier task, simulated targets |
| `BurgersVec-debug` | 64 | 5 | 0.1 | Smoke tests only |
| `BurgersEnergy-v0` | | | | Placeholder for a task that accounts for control effort. Not implemented |

Do not report results on `BurgersVec-debug`. With such a short simulation time many targets are reached without any control.

**Key Parameters:**
- `sim_time`: Physical simulation time. Shortening it changes the task, because less forcing is applied and targets stay closer to the initial state
- `time_step`: Upper bound on the solver substep. The substep used divides each control step exactly
- `spatial_size`: Higher values = more detailed spatial resolution but slower computation
- `target_type`: `"random"` or `"simulated"` (default)
- `reward_type`: Training reward. `"multiscale_exp"` (main task), `"exp_scaled_mse"` (default), `"vanilla"`, or `"inverse_mse"`

## Adding Custom Environment Specifications

You can add new environment configurations in two ways:

### Method 1: Runtime Registration (Recommended)

```python
from burgers_control import add_environment_spec
import gymnasium as gym

# Add a custom high-resolution environment
add_environment_spec(
    "BurgersVec-highres",
    spatial_size=256,        # Higher spatial resolution
    num_time_points=20,      # Longer episodes  
    viscosity=0.005,         # Lower viscosity (more turbulent)
    sim_time=0.5,           # Custom simulation time
    reward_type="vanilla",   # Different reward function
    mse_scaling_factor=2e3
)

# Now use it like any registered environment
env = gym.make("BurgersVec-highres")

# Or get the preset for vectorized training
from burgers_control import get_environment_kwargs, make_burgers_vec_env
kwargs = get_environment_kwargs("BurgersVec-highres")
vec_env = make_burgers_vec_env(num_envs=1024, **kwargs)
```

### Method 2: Source Code Registration

Edit `burgers_control/register.py` and add to `register_burgers_environments()`:

```python
# Add this inside register_burgers_environments()
register(
    id="BurgersVec-custom",
    entry_point=make_burgers_env,
    kwargs={
        "spatial_size": 256,
        "num_time_points": 15,
        "viscosity": 0.02,
        "sim_time": 2.0,
        "reward_type": "inverse_mse",
        # ... other parameters
    },
)
```

## Core Components

### Environment System
- **`BurgersEnv`**: Single environment with standard Gymnasium interface
- **`BurgersOnTheFlyVecEnv`**: Vectorized environment for high-performance training
- **Automatic Registration**: Standard `gym.make()` interface
- **Goal-Conditioned**: Observations include both current and target states

### Training & Evaluation
- **PPO Agent**: Actor-critic with customizable architectures
- **Policy Pretraining**: Supervised learning initialization
- **Multiple Reward Functions**: `vanilla`, `inverse_mse`, `exp_scaled_mse`
- **Automatic Checkpointing**: Save/load with metadata

### Data Generation
- **On-the-fly Generation**: No pre-generated datasets required
- **Realistic Initial Conditions**: Dual Gaussian bumps with random parameters
- **Physical Forcing**: Spatio-temporal Gaussian forcing terms
- **Batch Processing**: Memory-efficient generation for large datasets

## Training Workflows

### 1. Basic PPO Training

```bash
burgers-train \
    --env_id BurgersRandom-v0 \
    --num_envs 8192 \
    --total_timesteps 100000000 \
    --learning_rate 1e-5 \
    --save_every 100
```

### 2. Training with Policy Pretraining

First, generate training data and pretrain the policy:
```bash
# Generate training data
python -m burgers_control.burgers \
    --mode full \
    --train_file "/path/to/burgers_train" \
    --test_file "/path/to/burgers_test" \
    --num_train_trajectories 50000

# Pretrain policy with supervised learning
burgers-pretrain \
    --train_file_path /path/to/burgers_train \
    --exp_name "policy_pretrain" \
    --num_epochs 500 \
    --learning_rate 5e-4
```

Then use pretrained policy to initialize PPO:
```bash
burgers-train \
    --env_id BurgersRandom-v0 \
    --pretrained_policy_path pretrained_models/policy_pretrain_best.pt \
    --policy_learning_rate_multiplier 0.1 \
    --total_timesteps 50000000
```

### 3. Hyperparameter Tuning

```bash
burgers-train \
    --env_id BurgersRandom-v0 \
    --num_envs 8192 \
    --learning_rate 3e-5 \
    --ent_coef 1e-4 \
    --num_minibatches 512 \
    --update_epochs 20 \
    --clip_coef 0.1 \
    --hidden_dims 1024 1024 1024 \
    --act_fn gelu
```

It is highly recommended to tune the `learning_rate`, `ent_coef`, `num_minibatches` and `update_epochs` to get the best performance.

## Evaluation

### Test Dataset Evaluation

```bash
# Evaluate agent on test dataset (final_state mode - default)
burgers-eval \
    --checkpoint_path checkpoints/run_name/agent_final.pt \
    --test_file_path /path/to/test/dataset \
    --num_trajectories 50 \
    --mode final_state

# More challenging evaluation (next_state mode)
burgers-eval \
    --checkpoint_path checkpoints/run_name/agent_final.pt \
    --test_file_path /path/to/test/dataset \
    --mode next_state
```

**Evaluation Modes:**
- `final_state`: Agent knows the final target throughout the trajectory (easier)
- `next_state`: Agent must follow intermediate states step-by-step (harder)

### Environment Validation

```bash
# Environment consistency check (should give MSE ≈ 0)
burgers-eval \
    --train_file_path /path/to/training/dataset \
    --num_trajectories 50
```

### Task Evaluation

```bash
burgers-eval-env \
    --checkpoint_path checkpoints/run_name/agent_final.pt \
    --num_episodes 512 \
    --seed 0
```

All policies run on the same seeded tasks. The output reports how early the state first reaches the target (MSE below 1e-3), how well it stays there, the final error, the return, and the control effort. Without `--checkpoint_path` only the reference controllers run.

Results on `BurgersRandom-v0`, 1024 tasks, `--seed 20261225`. The PPO agent is one training run of 100M steps (seed 1, 8192 environments, default settings).

| Policy | Return | First step on target (median) | On target at the end | Mean squared action |
|---|---|---|---|---|
| Model-based feedback | 7.34 | 3 | 100% | 10.0 |
| PPO, mean action | 1.49 | 3 | 17.7% | 7.4 |
| PPO, sampled action | 0.27 | 7 | 0% | 10.5 |
| Zero action | 0.00 | never | 0% | 0 |

Results on `BurgersVec-v0`, 512 tasks, `--seed 20261225`. The PPO agent is one training run of 100M steps.

| Policy | Return | First step on target (median) | On target at the end | Mean squared action |
|---|---|---|---|---|
| Model-based feedback | 7.87 | 3 | 97.9% | 5.2 |
| PPO, mean action | 6.68 | 4 | 98.4% | 2.1 |
| PPO, sampled action | 3.76 | 4 | 87.7% | 3.0 |
| Zero action | 0.02 | 10 | 1.2% | 0 |

On `BurgersRandom-v0` the first-step column covers only the tasks that reach the target: 24% for the PPO mean action and 1% for the sampled action. PPO brings the median final MSE from 0.29 (zero action) to 0.0023, which is still above the 0.001 threshold. This task is not solved by PPO with the default settings.

The model-based feedback controller (`baselines.py`) knows the equation. It applies the forcing that holds the target and adds proportional feedback. It shows that a task is solvable and is not time-optimal. The training log reports returns of sampled actions under the training reward, which are not comparable to the scores above.

## Data Generation (Optional)

While the package generates data on-the-fly for training, you can also generate datasets for evaluation and pretraining:

### Quick Dataset Generation

```bash
# Small dataset for development
python -m burgers_control.burgers \
    --mode small \
    --train_file "/path/to/burgers_train_small" \
    --test_file "/path/to/burgers_test_small" \
    --validate

# Full production dataset
python -m burgers_control.burgers \
    --mode full \
    --train_file "/path/to/burgers_train_full" \
    --test_file "/path/to/burgers_test_full" \
    --batch_size 8192
```

### Custom Dataset Parameters

```bash
python -m burgers_control.burgers \
    --mode full \
    --train_file "/path/to/custom_train" \
    --test_file "/path/to/custom_test" \
    --num_train_trajectories 50000 \
    --num_test_trajectories 25 \
    --spatial_size 256 \
    --viscosity 0.02 \
    --sim_time 0.8
```

## Advanced Usage

### Custom Environment Creation

```python
from burgers_control import make_burgers_vec_env, get_environment_kwargs

# Start from the benchmark preset and modify it
kwargs = get_environment_kwargs("BurgersRandom-v0")
kwargs.update({
    "spatial_size": 256,      # Higher resolution
    "num_time_points": 20,    # Longer episodes
    "viscosity": 0.005,       # Lower viscosity
})
custom_env = make_burgers_vec_env(num_envs=1024, **kwargs)

# Or register the configuration and reuse it by name
from burgers_control import add_environment_spec
add_environment_spec("BurgersVec-mytask", **kwargs)
env = make_burgers_vec_env(num_envs=64, **get_environment_kwargs("BurgersVec-mytask"))
```

### Load and Test Agents

```python
from burgers_control.ppo import load_saved_agent
import torch

# Load trained agent
agent, metadata = load_saved_agent("checkpoint.pt")
agent.eval()

# Create environment and test
import gymnasium as gym
env = gym.make("BurgersRandom-v0")
obs, _ = env.reset()

# Get action (deterministic)
with torch.no_grad():
    action = agent.actor_mean(torch.tensor(obs, dtype=torch.float32))
```

### Integration with Other RL Libraries

```python
# Use with Stable-Baselines3
import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("BurgersRandom-v0")
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=1000000)

# Use with CleanRL patterns
from burgers_control import get_environment_kwargs, make_burgers_vec_env
vec_env = make_burgers_vec_env(num_envs=64, **get_environment_kwargs("BurgersRandom-v0"))
```

## Package Structure

```
burgers_control/
├── __init__.py                 # Package initialization with Gymnasium registration
├── burgers/                    # PDE simulation and dataset generation
│   └── time_plan.py           # Substep plan shared by all simulators
├── burgers_onthefly_env.py     # Vectorized environment (core implementation)
├── register.py                 # Gymnasium environment registration + legacy compatibility
├── baselines.py                # Reference controllers
├── targets.py                  # Random holdable targets
├── ppo.py                      # PPO training script
├── train.py                    # Console entry point for ppo.py
├── pretrain_policy.py          # Policy pretraining with supervised learning
├── eval_on_testset.py          # Test dataset evaluation
├── eval_on_env.py              # Environment evaluation
├── layers.py                   # Neural network layers
├── utils/                      # Utility modules
│   ├── save_load.py           # Model persistence with metadata
│   └── utils.py               # General utilities
└── mmdit/                      # MMDIT neural architectures
    ├── adaptive_attention.py
    ├── mmdit_generalized_pytorch.py
    └── mmdit_pytorch.py
```

## Monitoring and Logging

Training logs to Weights & Biases. Set `WANDB_MODE=offline` or `WANDB_MODE=disabled` to train without an account:

```bash
# Set up W&B (optional)
export WANDB_API_KEY=your_key
export WANDB_ENTITY=your_entity
```

Logged metrics include:
- Episode return of the sampled policy, averaged over the latest batch
- Action standard deviation and fraction of clipped action coordinates
- Learning rates (policy & critic)
- Policy and value losses
- KL divergence and entropy
- Training speed (steps/second)

## Environment Variables

Create a `.env` file for configuration:

```bash
cp .env-example .env
```

Edit `.env`:
```bash
# Weights & Biases (optional)
WANDB_API_KEY=your_wandb_key
WANDB_ENTITY=your_entity
```

## Troubleshooting

### Quick Verification

```bash
# Run the tests
python -m pytest tests

# Test package installation
python -c "import burgers_control; print('✓ Package installed')"

# Test Gymnasium registration
python -c "import gymnasium as gym; import burgers_control; env = gym.make('BurgersRandom-v0'); print('✓ Gymnasium integration working')"

# Test environment consistency
burgers-eval \
    --train_file_path /path/to/training/dataset \
    --num_trajectories 5
# Expected: MSE ≈ 0.0
```

### Common Issues

1. **Import errors**: Ensure installed with `pip install -e .`
2. **Slow training**: Enable compilation with `--compile`
3. **Memory issues**: Reduce `num_envs` or use smaller environments (`BurgersVec-debug`)
4. **Environment not found**: Check `burgers_control.list_registered_environments()`

## Citation

If you use this package in your research, please cite:

```bibtex
@software{burgers_control,
  title={Burgers Control: Reinforcement Learning for PDE Control},
  author={Wenhao Deng},
  year={2024},
  url={https://github.com/w3nhao/burgers-control}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.