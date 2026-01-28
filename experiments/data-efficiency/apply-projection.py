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
from tqdm import tqdm
import pdb

# Add parent directory to path to import model
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from model.fno import FNO2d
from model.utilities_module import LpLoss, get_Lap_eigfunc_sq_proj_2d, Lap_eigfunc_sum_sq_2d
from torch.utils.data import TensorDataset, DataLoader


def load_model_and_config(exp_dir):
    """Load model and config from experiment directory."""
    exp_path = Path(exp_dir)
    config_file = exp_path / 'config.yml'
    model_file = exp_path / 'model_dict.pt'
    
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    # Load config
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load model state dict
    model_dict = torch.load(model_file, map_location='cpu')
    
    # Get model key (usually 'model0' for single MC loop)
    model_key = 'model0' if 'model0' in model_dict else list(model_dict.keys())[0]
    state_dict = model_dict[model_key]
    
    return config, state_dict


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
    Evaluate model on test data and compute error with respect to projection.
    
    Args:
        model: FNO model
        x_test: Test input data (N_test, channels, nx, ny)
        y_test: Test true output data (N_test, channels, nx, ny)
        K: Number of eigenfunctions to use in each direction
        device: torch device
        batch_size: Batch size for evaluation
    
    Returns:
        Average relative L2 error in projection space
    """
    model.eval()
    
    # Create data loader
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    
    total_error = 0.0
    N_test = len(x_test)
    
    loss = LpLoss(size_average=False, reduction=True)
    loss_vec = LpLoss(size_average=False, reduction=False)

    with torch.no_grad():
        for x, y_true in tqdm(test_loader, desc="Evaluating"):
            x = x.to(device)
            y_true = y_true.to(device)
            
            # Get model prediction
            y_pred = model(x)
            
            # Project both true and predicted solutions onto eigenfunctions
            # get_Lap_eigfunc_sq_proj_2d returns (batch, channels, k1, k2)
            y_pred_proj = get_Lap_eigfunc_sq_proj_2d(y_pred, K, K)
            y_pred = Lap_eigfunc_sum_sq_2d(y_pred_proj, y_pred.shape[-2:])
            
            # Compute relative L2 error in projection space
            # Flatten the projection coefficients
            batch_size_batch = y_true.shape[0]
            y_true_flat = y_true.reshape(batch_size_batch, -1)
            y_pred_flat = y_pred.reshape(batch_size_batch, -1)

            error = loss(y_pred_flat, y_true_flat)
            total_error += error.item()
            
    
    avg_error = total_error / N_test
    return avg_error


def main():
    """Main function to process all FNO experiments."""
    # Get experiment directory
    base_dir = Path(__file__).parent
    exp_dirs = sorted(glob(str(base_dir / 'fno-exp*/')))
    
    if len(exp_dirs) == 0:
        print("No FNO experiment directories found!")
        return
    
    print(f"Found {len(exp_dirs)} FNO experiment directories")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Results storage
    results = []
    
    # Process each experiment
    for exp_dir in exp_dirs:
        exp_name = Path(exp_dir).name
        print(f"\n{'='*80}")
        print(f"Processing: {exp_name}")
        print(f"{'='*80}")
        
        try:
            # Load model and config
            config, state_dict = load_model_and_config(exp_dir)
            
            # Load test data
            x_test, y_test = load_test_data(config, device)
            
            # Determine output space shape from test data
            s_outputspace = tuple(y_test.shape[-2:])
            
            # Create model with correct output space shape
            model = create_model_from_config(config, s_outputspace, device)
            
            # Load model weights
            model.load_state_dict(state_dict)
            
            # Get K (number of eigenfunctions) - use N_modes from config
            K = int(config['N_modes'])
            print(f"Using K={K} eigenfunctions (from N_modes)")
            
            # Evaluate projection error
            batch_size = int(config.get('batch_size', 32))
            proj_error = evaluate_projection_error(
                model, x_test, y_test, K, device, batch_size=batch_size
            )
            
            print(f"Projection error (K={K}): {proj_error:.6f}")
            
            # Store results
            results.append({
                'experiment': exp_name,
                'N_train': config.get('N_train'),
                'K': K,
                'projection_error': proj_error
            })
            
        except Exception as e:
            print(f"Error processing {exp_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Print summary
    print(f"\n{'='*80}")
    print("Summary of Results")
    print(f"{'='*80}")
    print(f"{'Experiment':<20} {'N_train':<10} {'K':<5} {'Projection Error':<20}")
    print("-" * 80)
    for r in results:
        print(f"{r['experiment']:<20} {r['N_train']:<10} {r['K']:<5} {r['projection_error']:<20.6f}")
    
    # Save results to file
    results_file = base_dir / 'projection_errors.yaml'
    with open(results_file, 'w') as f:
        yaml.dump(results, f, default_flow_style=False, sort_keys=False)
    print(f"\nResults saved to: {results_file}")


if __name__ == '__main__':
    main()
