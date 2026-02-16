#!/usr/bin/env python3
"""
Generate experiment directories and config files for DNO hyperparameter search
on the Helmholtz problem. Each directory contains a config.yml based on the
example config.yml with the specified hyperparameters.
"""

import yaml
from pathlib import Path
from itertools import product

BASE_DIR = Path(__file__).parent
CONFIG_TEMPLATE = BASE_DIR / "config.yml"

# Hyperparameter search space (must match keys in config.yml)
HYPERPARAMS = {
    "N_modes": [8, 12, 16],
    "width": [32, 64, 96],
    "N_layers": [3, 4, 5],
    "epochs": [200, 300],
    "batch_size": [15, 25],
}


def main():
    with open(CONFIG_TEMPLATE) as f:
        base_config = yaml.safe_load(f)

    param_names = list(HYPERPARAMS.keys())
    param_values = list(HYPERPARAMS.values())

    for exp_num, combination in enumerate(product(*param_values)):
        exp_name = f"dno-exp{exp_num:03d}"
        exp_dir = BASE_DIR / exp_name
        exp_dir.mkdir(exist_ok=True)

        config = dict(base_config)
        config["save_prefix"] = f"experiments/dno-hyperparam-helmholtz/{exp_name}/"
        for name, value in zip(param_names, combination):
            config[name] = value
        # Keep DNO_layers in sync with N_layers
        if "N_layers" in param_names:
            config["DNO_layers"] = combination[param_names.index("N_layers")]

        config_path = exp_dir / "config.yml"
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        print(f"Created: {exp_name}  Params: {dict(zip(param_names, combination))}")

    n_total = len(list(product(*param_values)))
    print(f"\nGenerated {n_total} experiment configurations.")


if __name__ == "__main__":
    main()
