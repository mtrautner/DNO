#!/usr/bin/env python3
"""
Generate experiment directories and config files for hyperparameter search.
Each directory contains a config.yml file based on the code_debug template.
"""

import os
import yaml
from pathlib import Path
from itertools import product


# Base directory for experiments
BASE_DIR = Path(__file__).parent

# Template config based on code_debug/config.yml
BASE_CONFIG = {
    'data_path': "data-generation/darcy/darcy_flow_2d_coarse2.mat",
    'data_is_mat': True,
    'N_modes': 12,  # Default, will be overridden by hyperparams
    'width': 64,  # Default, will be overridden by hyperparams
    'N_train': 800,
    'N_val': 248,
    'N_test': 200,
    'epochs': 100, # Default, will be overridden by hyperparams
    'batch_size': 25,# Default, will be overridden by hyperparams
    'N_layers': 4,  # Default, will be overridden by hyperparams
    'save_prefix': None,  # Will be set per experiment
    'USE_CUDA': True,
    'lr': 0.001, 
    'shuffle': False,
    'd_in': 1,
    'd_out': 1,
    'spatial_d': 2,
    'input_data_name': "coeff",
    'output_data_name': "sol",
    'FLAG_save_model': True,
    'FLAG_save_plots': False,
    'project': True,
    'domain': 'Square',
    'project_modes': 16,
    'add_bc': False
}

# Hyperparameter search space
HYPERPARAMS = {
    'N_modes': [8, 12],
    'width': [32, 64, 96],
    'N_layers': [3, 4, 5],
    'epochs': [300],
    'batch_size': [15, 25]
}

# For DNO experiments, you can also include:
# DNO_HYPERPARAMS = {
#     'N_modes': [8, 12, 16],
#     'width': [32, 64, 96],
#     'DNO_layers': [1, 2, 3, 4],
#     'FNO_layers': [0, 1, 2, 3],
#     'lr': [0.0001, 0.001],
# }


def generate_configs(hyperparams, base_config, experiment_type='fno'):
    """
    Generate experiment directories and config files.
    
    Args:
        hyperparams: Dictionary of hyperparameter names to lists of values
        base_config: Base configuration dictionary
        experiment_type: 'fno' or 'dno' to determine config structure
    """

    param_names = list(hyperparams.keys())
    param_values = list(hyperparams.values())
    
    experiment_num = 0
    for combination in product(*param_values):
        # Create experiment name
        exp_name = f"{experiment_type}-exp{experiment_num:03d}"
        exp_dir = BASE_DIR / exp_name
        exp_dir.mkdir(exist_ok=True)
        
        # Create config
        config = base_config.copy()
        config['save_prefix'] = f"experiments/{BASE_DIR.name}/{exp_name}/"
        
        # Add hyperparameters
        for param_name, param_value in zip(param_names, combination):
            config[param_name] = param_value
        
        # Add experiment-specific parameters
        if experiment_type == 'dno':
            config['domain'] = 'Square'
            config['DNO_layers'] = combination[param_names.index('DNO_layers')] if 'DNO_layers' in param_names else 4
            config['FNO_layers'] = combination[param_names.index('FNO_layers')] if 'FNO_layers' in param_names else 0
            config['Q_bias'] = False
        else:  # FNO
            # N_layers is already in the config
            pass
        
        # Write config file
        config_path = exp_dir / 'config.yml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Created: {exp_name}")
        print(f"  Config: {config_path}")
        print(f"  Params: {dict(zip(param_names, combination))}")
        print()
        
        experiment_num += 1
    
    print(f"Generated {experiment_num} experiment configurations")


def generate_grid_search(hyperparams, base_config, experiment_type='fno'):
    """
    Generate a grid search over all hyperparameter combinations.
    """
    generate_configs(hyperparams, base_config, experiment_type)

if __name__ == '__main__':
    import sys
    
    # Determine experiment type from directory name
    exp_type = 'fno' if 'fno' in BASE_DIR.name.lower() else 'dno'

    generate_grid_search(HYPERPARAMS, BASE_CONFIG, exp_type)

