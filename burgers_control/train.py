"""Console entry point for PPO training, equivalent to ``python -m burgers_control.ppo``."""
import runpy


def main():
    runpy.run_module("burgers_control.ppo", run_name="__main__")
