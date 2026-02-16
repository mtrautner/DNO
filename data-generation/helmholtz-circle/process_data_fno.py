"""
Process helmholtz_circle *.npz for FNO training.

Reads coeffs (N, 128, 128), bcs (N,), sols (N, 128, 128), then returns:
  - input_all (coeffs_and_bcs): (n, 2, 128, 128)
  - output_all (sols): (n, 1, 128, 128)
  - mask: (1, 128, 128) with 1 inside the disk (radius 0.5), 0 outside.
         Used so train/val/test errors are computed only over points inside the circle.
"""

import numpy as np


def load_and_preprocess(data_path, n=4000):
    """
    Load helmholtz circle npz and return (input_all, output_all, mask).
    Grid is [-0.5, 0.5] x [-0.5, 0.5]; disk has radius 0.5.
    """
    data = np.load(data_path)
    coeffs = data["coeffs"]
    bcs = data["bcs"]
    sols = data["sols"]

    n = min(n, coeffs.shape[0])
    coeffs = coeffs[:n]
    bcs = bcs[:n]
    sols = sols[:n]

    ny, nx = coeffs.shape[1], coeffs.shape[2]
    # Grid on [-0.5, 0.5] (same as solve_helmholtz sample_on_grid default)
    x_lin = np.linspace(-0.5, 0.5, nx)
    y_lin = np.linspace(-0.5, 0.5, ny)
    X, Y = np.meshgrid(x_lin, y_lin, indexing="ij")
    radius = 0.5
    mask = ((X ** 2 + Y ** 2) <= radius ** 2).astype(np.float32)
    mask = np.expand_dims(mask, axis=0)  # (1, 128, 128)

    coeffs_expanded = np.expand_dims(coeffs, axis=1)
    bcs_expanded = np.broadcast_to(
        bcs[:, np.newaxis, np.newaxis, np.newaxis],
        (n, 1, ny, nx),
    ).copy()
    coeffs_and_bcs = np.concatenate([coeffs_expanded, bcs_expanded], axis=1)
    sols_expanded = np.expand_dims(sols, axis=1)

    return coeffs_and_bcs, sols_expanded, mask
