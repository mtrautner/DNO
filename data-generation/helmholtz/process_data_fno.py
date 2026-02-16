"""
Process helmholtz_small.npz for FNO training.

Reads coeffs (N, 128, 128), bcs (N,), and sols (N, 128, 128), then returns:
  - input_all (coeffs_and_bcs): (n, 2, 128, 128)
  - output_all (sols): (n, 1, 128, 128)

Used by train_fno.py when config specifies a preprocess module; no data is saved.
"""

import numpy as np


def load_and_preprocess(data_path, n=4000):
    """
    Load helmholtz_small.npz from data_path and return (input_all, output_all)
    for FNO: input_all (n, 2, 128, 128), output_all (n, 1, 128, 128).
    """
    data = np.load(data_path)
    coeffs = data["coeffs"]
    bcs = data["bcs"]
    sols = data["sols"]

    n = min(n, coeffs.shape[0])
    coeffs = coeffs[:n]
    bcs = bcs[:n]
    sols = sols[:n]

    # Coeffs: (n, 128, 128) -> (n, 1, 128, 128)
    coeffs_expanded = np.expand_dims(coeffs, axis=1)

    # BCs: (n,) -> (n, 1, 128, 128) by broadcasting scalar to spatial grid
    bcs_expanded = np.broadcast_to(
        bcs[:, np.newaxis, np.newaxis, np.newaxis],
        (n, 1, coeffs.shape[1], coeffs.shape[2]),
    ).copy()

    # Concatenate coeffs and bcs along channel -> (n, 2, 128, 128)
    coeffs_and_bcs = np.concatenate([coeffs_expanded, bcs_expanded], axis=1)

    # Sols: (n, 128, 128) -> (n, 1, 128, 128)
    sols_expanded = np.expand_dims(sols, axis=1)

    return coeffs_and_bcs, sols_expanded


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "helmholtz_small.npz"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    inp, out = load_and_preprocess(path, n=n)
    print("input_all shape:", inp.shape)
    print("output_all shape:", out.shape)
