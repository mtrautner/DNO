"""
Train the least-squares regression operator (Regression2d) on a single config.

Mirrors the data loading and error evaluation of train_dno.py / train_fno.py, but
replaces the SGD training loop with a single deterministic ridge least-squares solve
(Regression2d.optimize). Saves the total time elapsed alongside the train/val/test
errors in final_errors.yaml.
"""

import torch
import numpy as np
import os, sys
import importlib.util
from importlib import import_module
from timeit import default_timer
import yaml

from model.regression import Regression2d
from model.utilities_module import LpLoss, LpLossMasked, count_params


def train_regression(config_yml_path):

    # read yaml
    with open(config_yml_path, 'r') as f:
        config = yaml.safe_load(f)

    # Set up parameters from config
    save_prefix = config['save_prefix']
    data_path = config['data_path']
    N_modes = int(config['N_modes'])
    N_train = int(config['N_train'])
    N_val = int(config['N_val'])
    N_test = int(config['N_test'])
    lam = float(config['lambda'])                      # ridge regularization strength
    input_data_name = config['input_data_name']
    output_data_name = config['output_data_name']
    shuffle = config['shuffle']
    data_is_mat = config['data_is_mat']
    spatial_d = config['spatial_d']
    assert spatial_d == 2, "This code is currently set up for 2D problems only."

    d_in = config['d_in']
    d_out = config['d_out']
    bias = config.get('bias', False)
    domain = config.get('domain', 'Square')
    circle_radius = config.get('circle_radius', 0.5)
    circle_extent = config.get('circle_extent', 0.5)

    FLAG_save_model = config['FLAG_save_model']

    if data_is_mat:
        from scipy.io import loadmat

    ################################################################
    # load and process data (mirrors train_dno.py)
    ################################################################
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device is", device)

    savepath = save_prefix
    os.makedirs(savepath, exist_ok=True)

    bcs_all = None
    mesh_coords_np = None
    mesh_weights_np = None
    mask_inside = None
    if config.get('preprocess'):
        preprocess_spec = config['preprocess'].strip()
        if ':' in preprocess_spec:
            mod_path, func_name = preprocess_spec.rsplit(':', 1)
        else:
            mod_path, func_name = preprocess_spec.rsplit('.', 1)
        if '-' in mod_path:
            project_root = os.path.dirname(os.path.abspath(__file__))
            file_path = os.path.join(project_root, mod_path.replace('.', os.sep) + '.py')
            spec = importlib.util.spec_from_file_location("preprocess_mod", file_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        else:
            mod = import_module(mod_path)
        preprocess_fn = getattr(mod, func_name)
        n_total = N_train + N_val + N_test
        result = preprocess_fn(data_path, n=n_total)
        if len(result) == 5:
            input_all, output_all, bcs_all_np, mesh_coords_np, mesh_weights_np = result
            bcs_all = torch.tensor(bcs_all_np, dtype=torch.float32, device=device)
        elif len(result) == 4:
            input_all, output_all, mask_inside, bcs_all_np = result
            bcs_all = torch.tensor(bcs_all_np, dtype=torch.float32, device=device)
        elif len(result) == 3:
            input_all, output_all, bcs_all_np = result
            bcs_all = torch.tensor(bcs_all_np, dtype=torch.float32, device=device)
        else:
            input_all, output_all = result
            bcs_all = None
        print("Loaded data via preprocess:", preprocess_spec)
    elif data_is_mat:
        data = loadmat(data_path)
        input_all = data[input_data_name]
        output_all = data[output_data_name]
    else:
        data = np.load(data_path, allow_pickle=True).item()
        input_all = data[input_data_name]
        output_all = data[output_data_name]

    if input_all.ndim == 3:
        input_all = np.expand_dims(input_all, axis=1)
        assert d_in == 1, "Input data should have one channel if the input data has only 3 axes"
    elif input_all.ndim == 4:
        assert input_all.shape[1] == d_in, "Input data should have %d channels, but has %d" % (d_in, input_all.shape[1])

    if output_all.ndim == 3:
        output_all = np.expand_dims(output_all, axis=1)
    elif output_all.ndim == 4:
        assert output_all.shape[1] == d_out, "Output data should have %d channels, but has %d" % (d_out, output_all.shape[1])

    input_all = torch.tensor(input_all, dtype=torch.float32, device=device)
    output_all = torch.tensor(output_all, dtype=torch.float32, device=device)

    mask_tensor = None
    if mask_inside is not None:
        mask_tensor = torch.tensor(mask_inside, dtype=torch.float32, device=device)

    N_max = input_all.shape[0]
    assert N_train + N_val + N_test <= N_max, \
        "N_train + N_val + N_test must be <= total number of samples (%d)." % N_max

    # Train from the beginning, validation before test, test from the end
    x_train = input_all[:N_train, ...]
    y_train = output_all[:N_train, ...]
    x_val = input_all[-(N_test + N_val):-N_test, ...]
    y_val = output_all[-(N_test + N_val):-N_test, ...]
    x_test = input_all[-N_test:, ...]
    y_test = output_all[-N_test:, ...]

    if shuffle:
        idx = torch.randperm(N_train)
        x_train = x_train[idx, ...]
        y_train = y_train[idx, ...]

    # Optional boundary conditions: predictions are compared as (out + bcs) vs y, so the
    # operator is fit to (y - bcs), matching train_dno.py's out + bcs convention.
    bcs_train = bcs_val = bcs_test = None
    if bcs_all is not None:
        s1, s2 = output_all.shape[-2], output_all.shape[-1]
        bcs_train = bcs_all[:N_train].view(-1, 1, 1, 1).expand(-1, 1, s1, s2)
        bcs_val = bcs_all[-(N_test + N_val):-N_test].view(-1, 1, 1, 1).expand(-1, 1, s1, s2)
        bcs_test = bcs_all[-N_test:].view(-1, 1, 1, 1).expand(-1, 1, s1, s2)
        if shuffle:
            bcs_train = bcs_all[:N_train][idx].view(-1, 1, 1, 1).expand(-1, 1, s1, s2)

    # Error metric: masked loss for grid data with an interior mask; otherwise LpLoss
    # (with mesh quadrature weights when present), same as train_dno.py.
    if mask_tensor is not None:
        loss_func = LpLossMasked(mask_tensor, size_average=True, reduction=True)
    else:
        loss_func = LpLoss(size_average=True, reduction=True, weights=mesh_weights_np)

    # Collocation points / weights for the Circle domain (point-mode projection)
    colloc_xy = None
    colloc_weights = None
    if domain == 'Circle' and mesh_coords_np is not None and mesh_weights_np is not None:
        colloc_xy = torch.tensor(mesh_coords_np, dtype=torch.float32, device=device)
        colloc_weights = torch.tensor(mesh_weights_np, dtype=torch.float32, device=device)

    print("x_train shape:", tuple(x_train.shape))
    print("y_train shape:", tuple(y_train.shape))

    ################################################################
    # build model and fit (deterministic least-squares solve)
    ################################################################
    s_outputspace = tuple(y_train.shape[-2:])
    model = Regression2d(
        modes1=N_modes, modes2=N_modes, s_outputspace=s_outputspace,
        d_in=d_in, d_out=d_out, bias=bias, domain=domain,
        circle_radius=circle_radius, circle_extent=circle_extent,
    ).to(device)
    print(model)
    print("Regression parameter count:", count_params(model))

    # Fit target: subtract boundary conditions if present
    y_train_fit = (y_train - bcs_train) if bcs_train is not None else y_train

    t0 = default_timer()
    model.optimize(x_train, y_train_fit, lam=lam, colloc_xy=colloc_xy, weights=colloc_weights)
    t_solve = default_timer() - t0
    print("Least-squares solve time (sec):", t_solve)

    ################################################################
    # evaluation (same relative L2 error as train_fno.py / train_dno.py)
    ################################################################
    train_error = model.relative_error(x_train, y_train, loss_func=loss_func,
                                        colloc_xy=colloc_xy, weights=colloc_weights, bcs=bcs_train)
    val_error = model.relative_error(x_val, y_val, loss_func=loss_func,
                                     colloc_xy=colloc_xy, weights=colloc_weights, bcs=bcs_val)
    test_error = model.relative_error(x_test, y_test, loss_func=loss_func,
                                      colloc_xy=colloc_xy, weights=colloc_weights, bcs=bcs_test)

    total_time = default_timer() - t0
    print("Average relative L2 train:", train_error)
    print("Average relative L2 validation:", val_error)
    print("Average relative L2 test:", test_error)
    print("Total time elapsed (sec):", total_time)

    if FLAG_save_model:
        torch.save({'model0': model.state_dict()}, savepath + 'model_dict.pt')

    with open(savepath + 'final_errors.yaml', 'w') as f:
        yaml.dump({
            'Average relative L2 train': train_error,
            'Average relative L2 validation': val_error,
            'Average relative L2 test': test_error,
            'Least-squares solve time (sec)': t_solve,
            'Total time elapsed (sec)': total_time,
            'Total time elapsed (min)': total_time / 60.0,
            'Model parameters': count_params(model),
        }, f)
    print("Saved results to", savepath + 'final_errors.yaml')


if __name__ == '__main__':
    config_path = sys.argv[1]
    train_regression(config_path)
