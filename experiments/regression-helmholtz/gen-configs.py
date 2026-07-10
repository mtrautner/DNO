#!/usr/bin/env python3
"""
Generate experiment directories and config files for the least-squares regression
model (least squares in the Dirichlet-Laplacian eigenbasis) on the Helmholtz problem.
Each directory contains a config.yml based on the example config.yml with the
specified hyperparameters.

The Helmholtz dataset (helmholtz_circle.npz) has 11000 samples, and 500 + 500 are
held out for validation and testing, so N_train is capped at 10000
(10000 + 500 + 500 = 11000).
"""

import yaml
from pathlib import Path
from itertools import product

BASE_DIR = Path(__file__).parent
CONFIG_TEMPLATE = BASE_DIR / "config.yml"

# Hyperparameter search space (must match keys in config.yml)
HYPERPARAMS = {
    "N_train": [10, 20, 40, 80, 150, 310, 625, 1250, 2500, 5000, 10000],
    "N_modes": [16, 32],
    "lambda": [0, 0.01, 0.1, 1],
}

# Additional lambda values swept over the same (N_train, N_modes) grid, appended AFTER
# the base grid so the base experiment numbering (reg-exp000..reg-exp087) is preserved.
# lambda = 1 was the most stable regularization, so lambda = 10 is added to probe further.
EXTRA_LAMBDAS = [10]


def write_config(base_config, exp_num, params):
    """Write reg-exp{exp_num}/config.yml with the given hyperparameters applied."""
    exp_name = f"reg-exp{exp_num:03d}"
    exp_dir = BASE_DIR / exp_name
    exp_dir.mkdir(exist_ok=True)

    config = dict(base_config)
    config["save_prefix"] = f"experiments/{BASE_DIR.name}/{exp_name}/"
    for name, value in params.items():
        config[name] = value

    with open(exp_dir / "config.yml", "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    print(f"Created: {exp_name}  Params: {params}")


def main():
    with open(CONFIG_TEMPLATE) as f:
        base_config = yaml.safe_load(f)

    param_names = list(HYPERPARAMS.keys())
    param_values = list(HYPERPARAMS.values())

    exp_num = 0
    # Base grid: product(N_train, N_modes, lambda) with lambda innermost
    for combination in product(*param_values):
        write_config(base_config, exp_num, dict(zip(param_names, combination)))
        exp_num += 1

    # Extra lambda sweeps over the same (N_train, N_modes) grid, continuing the numbering
    for lam in EXTRA_LAMBDAS:
        for n_train in HYPERPARAMS["N_train"]:
            for n_modes in HYPERPARAMS["N_modes"]:
                write_config(base_config, exp_num,
                             {"N_train": n_train, "N_modes": n_modes, "lambda": lam})
                exp_num += 1

    print(f"\nGenerated {exp_num} experiment configurations.")


if __name__ == "__main__":
    main()
