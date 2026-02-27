#!/usr/bin/env python3
"""
Apply FNO models to test data and evaluate error with respect to projection
onto Laplacian eigenfunctions.
"""

import torch
import numpy as np
import os
import sys
import yaml
from pathlib import Path
from glob import glob
from scipy.io import loadmat

# Add parent directory to path to import model
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from model.fno import FNO2d
from model.utilities_module import LpLoss, get_Lap_eigfunc_sq_proj_2d, Lap_eigfunc_sum_sq_2d
from torch.utils.data import TensorDataset, DataLoader


def load_config_and_model_dict(exp_dir):
    """Load config and full model state dict (all MC runs) from experiment directory."""
    exp_path = Path(exp_dir)
    config_file = exp_path / 'config.yml'
    model_file = exp_path / 'model_dict.pt'
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    model_dict = torch.load(model_file, map_location='cpu', weights_only=False)
    return config, model_dict


def get_model_state_keys(model_dict):
    """Return sorted list of keys that are model state dicts (e.g. 'model0', 'model1', ...)."""
    keys = [k for k in model_dict.keys() if isinstance(k, str) and k.startswith('model')]
    # Sort by integer suffix so model0, model1, ... order
    def sort_key(name):
        try:
            return int(name.replace('model', ''))
        except ValueError:
            return -1
    return sorted(keys, key=sort_key)


def create_model_from_config(config, s_outputspace, device):
    """Create FNO model from config."""
    # Get model parameters
    N_modes = int(config['N_modes'])
    width = int(config['width'])
    N_layers = int(config['N_layers'])
    d_in = int(config['d_in'])
    d_out = int(config['d_out'])
    
    # Create model with output space shape from data
    model = FNO2d(
        modes1=N_modes,
        modes2=N_modes,
        width=width,
        n_layers=N_layers,
        s_outputspace=s_outputspace,
        d_in=d_in,
        d_out=d_out
    ).to(device)
    
    return model


def load_test_data(config, device):
    """Load test data from config."""
    data_path = config['data_path']
    data_is_mat = config['data_is_mat']
    input_data_name = config['input_data_name']
    output_data_name = config['output_data_name']
    N_test = int(config['N_test'])

    # Allow script to find the data in the data-generation directory
    data_path = Path(__file__).parent.parent.parent / data_path
    
    # Load data
    if data_is_mat:
        data = loadmat(data_path)
    else:
        data = np.load(data_path, allow_pickle=True).item()
    
    input_all = data[input_data_name]
    output_all = data[output_data_name]
    
    # Handle dimensions
    if input_all.ndim == 3:
        input_all = np.expand_dims(input_all, axis=1)
    if output_all.ndim == 3:
        output_all = np.expand_dims(output_all, axis=1)
    
    # Convert to torch
    input_all = torch.tensor(input_all, dtype=torch.float32, device=device)
    output_all = torch.tensor(output_all, dtype=torch.float32, device=device)
    
    # Get test data (from the end)
    x_test = input_all[-N_test:, ...]
    y_test = output_all[-N_test:, ...]
    
    return x_test, y_test


def evaluate_projection_error(model, x_test, y_test, K, device, batch_size=32):
    """
    Evaluate model on test data: apply projection (project onto K eigenfunctions then
    sum back to physical space) to model output and compute relative L2 error vs true output.

    Args:
        model: FNO model
        x_test: Test input data (N_test, channels, nx, ny)
        y_test: Test true output data (N_test, channels, nx, ny)
        K: Number of eigenfunctions to use in each direction
        device: torch device
        batch_size: Batch size for evaluation

    Returns:
        Average relative L2 error (projected model output vs true)
    """
    model.eval()
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    total_error = 0.0
    N_test = len(x_test)
    loss = LpLoss(size_average=False, reduction=True)

    with torch.no_grad():
        for x, y_true in test_loader:
            x = x.to(device)
            y_true = y_true.to(device)
            y_pred = model(x)
            y_pred_proj = get_Lap_eigfunc_sq_proj_2d(y_pred, K, K)
            y_pred_recon = Lap_eigfunc_sum_sq_2d(y_pred_proj, y_pred.shape[-2:])
            error = loss(y_pred_recon, y_true)
            total_error += error.item()
    return total_error / N_test


def main():
    """Main function to process all FNO experiments: for each experiment, run every model
    in model_dict.pt, apply projection to outputs, compute errors, and save all per-run errors."""
    base_dir = Path(__file__).parent
    exp_dirs = sorted(glob(str(base_dir / 'fno-exp*/'))) + sorted(glob(str(base_dir / 'fno-project-exp*/')))
    exp_dirs = sorted(set(exp_dirs))  # dedupe and sort

    if len(exp_dirs) == 0:
        print("No FNO experiment directories found!")
        return

    print(f"Found {len(exp_dirs)} FNO experiment directories")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    results = []

    for exp_dir in exp_dirs:
        exp_path = Path(exp_dir)
        exp_name = exp_path.name
        print(f"\n{'='*80}")
        print(f"Processing: {exp_name}")
        print(f"{'='*80}")

        try:
            config, model_dict = load_config_and_model_dict(exp_dir)
            model_keys = get_model_state_keys(model_dict)
            if not model_keys:
                print(f"  No model keys found in model_dict, skipping.")
                continue

            x_test, y_test = load_test_data(config, device)
            s_outputspace = tuple(y_test.shape[-2:])
            K = int(config.get('project_modes', config.get('N_modes', 25)))
            batch_size = int(config.get('batch_size', 32))
            print(f"  Using K={K} eigenfunctions, {len(model_keys)} model(s) in state_dict")

            projection_errors_per_run = []
            for model_key in model_keys:
                model = create_model_from_config(config, s_outputspace, device)
                model.load_state_dict(model_dict[model_key])
                err = evaluate_projection_error(
                    model, x_test, y_test, K, device, batch_size=batch_size
                )
                projection_errors_per_run.append(float(err))
                print(f"  {model_key}: projection error = {err:.6f}")

            mean_err = float(np.mean(projection_errors_per_run))
            std_err = float(np.std(projection_errors_per_run)) if len(projection_errors_per_run) > 1 else 0.0
            print(f"  Mean projection error: {mean_err:.6f}" + (f" (std: {std_err:.6f})" if std_err else ""))

            # Save per-experiment projection errors (all runs)
            out_yaml = exp_path / 'projection_errors.yaml'
            with open(out_yaml, 'w') as f:
                yaml.dump({
                    'projection_errors_per_run': projection_errors_per_run,
                    'mean_projection_error': mean_err,
                    'std_projection_error': std_err,
                    'K': K,
                    'n_runs': len(projection_errors_per_run),
                }, f, default_flow_style=False, sort_keys=False)
            print(f"  Saved: {out_yaml}")

            results.append({
                'experiment': exp_name,
                'N_train': config.get('N_train'),
                'K': K,
                'projection_errors_per_run': projection_errors_per_run,
                'mean_projection_error': mean_err,
                'std_projection_error': std_err,
            })

        except Exception as e:
            print(f"Error processing {exp_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Summary and global results file
    print(f"\n{'='*80}")
    print("Summary of Results")
    print(f"{'='*80}")
    print(f"{'Experiment':<24} {'N_train':<10} {'K':<5} {'Mean Proj Err':<14} {'Runs'}")
    print("-" * 80)
    for r in results:
        n_runs = len(r['projection_errors_per_run'])
        print(f"{r['experiment']:<24} {r['N_train']:<10} {r['K']:<5} {r['mean_projection_error']:<14.6f} {n_runs}")

    results_file = base_dir / 'projection_errors_all.yaml'
    with open(results_file, 'w') as f:
        yaml.dump(results, f, default_flow_style=False, sort_keys=False)
    print(f"\nAll results saved to: {results_file}")


if __name__ == '__main__':
    main()
