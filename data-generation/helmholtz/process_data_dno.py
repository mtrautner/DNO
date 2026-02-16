"""
Process helmholtz_small.npz for DNO training.

Reads coeffs (N, 128, 128), bcs (N,), and sols (N, 128, 128), then returns:
  - input_all (coeffs): (n, 1, 128, 128)
  - output_all (sols): full solutions, shape (n, 1, 128, 128)
  - bcs: (n,) to add to model(x) to get the solution: out = model(x) + bcs

Used by train_dno.py when config specifies a preprocess module; no data is saved.
"""

import numpy as np


def load_and_preprocess(data_path, n=4000):
    """
    Load helmholtz_small.npz from data_path and return (input_all, output_all, bcs).
    For DNO: input_all (n, 1, 128, 128), output_all = sols (n, 1, 128, 128),
    bcs (n,) so that solution = model(x) + bcs; target is output_all (full sols).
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

    # Sols: (n, 128, 128) -> (n, 1, 128, 128) — full solution (target)
    sols_expanded = np.expand_dims(sols, axis=1)

    return coeffs_expanded, sols_expanded, bcs


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "helmholtz_small.npz"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    inp, out, bcs = load_and_preprocess(path, n=n)
    print("input_all (coeffs) shape:", inp.shape)
    print("output_all (sols) shape:", out.shape)
    print("bcs shape:", bcs.shape)
