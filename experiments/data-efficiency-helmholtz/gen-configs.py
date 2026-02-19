#!/usr/bin/env python3
"""
Generate experiment directories and config files for data efficiency experiments.
Each directory contains a config.yml file based on the config-fno.yml or config-dno.yml templates.
"""

import os
import yaml
from pathlib import Path


# Base directory for experiments
BASE_DIR = Path(__file__).parent

# Training data counts to test
N_TRAIN_VALUES = [10, 20, 40, 80, 150, 310, 625, 1250, 2500, 5000, 10000]

# Paths to template configs
FNO_TEMPLATE = BASE_DIR / 'config-fno.yml'
DNO_TEMPLATE = BASE_DIR / 'config-dno.yml'


def load_template(template_path):
    """Load a YAML template config file."""
    with open(template_path, 'r') as f:
        return yaml.safe_load(f)


def generate_experiments():
    """Generate experiment directories and config files for both FNO and DNO."""
    
    # Load templates
    fno_base_config = load_template(FNO_TEMPLATE)
    dno_base_config = load_template(DNO_TEMPLATE)
    
    print(f"Base directory: {BASE_DIR}")
    print(f"Training data counts: {N_TRAIN_VALUES}")
    print()
    
    # Generate FNO experiments
    print("Generating FNO experiments...")
    for exp_num, n_train in enumerate(N_TRAIN_VALUES):
        exp_name = f"fno-exp{exp_num:03d}"
        exp_dir = BASE_DIR / exp_name
        exp_dir.mkdir(exist_ok=True)
        
        # Create config
        config = fno_base_config.copy()
        config['N_train'] = n_train
        config['save_prefix'] = f"experiments/{BASE_DIR.name}/{exp_name}/"
        
        # Write config file
        config_path = exp_dir / 'config.yml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Created: {exp_name}")
        print(f"  Config: {config_path}")
        print(f"  N_train: {n_train}")
        print()
    
    # Generate DNO experiments
    print("Generating DNO experiments...")
    for exp_num, n_train in enumerate(N_TRAIN_VALUES):
        exp_name = f"dno-exp{exp_num:03d}"
        exp_dir = BASE_DIR / exp_name
        exp_dir.mkdir(exist_ok=True)
        
        # Create config
        config = dno_base_config.copy()
        config['N_train'] = n_train
        config['save_prefix'] = f"experiments/{BASE_DIR.name}/{exp_name}/"
        
        # Write config file
        config_path = exp_dir / 'config.yml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Created: {exp_name}")
        print(f"  Config: {config_path}")
        print(f"  N_train: {n_train}")
        print()
    
    print(f"Generated {len(N_TRAIN_VALUES)} FNO experiments and {len(N_TRAIN_VALUES)} DNO experiments")
    print(f"Total: {2 * len(N_TRAIN_VALUES)} experiment directories")


if __name__ == '__main__':
    generate_experiments()
