"""
Process helmholtz_circle *.npz for DNO training on mesh points.

Reads mesh_a, mesh_u (lists of length n_samples, each (n_meshpoints,)), bcs (n_samples,),
and mesh_coords (list of same (n_meshpoints, 2) or single array). Optionally mesh_weights.

Returns (all torch tensors, float32, CPU):
  - input_all: (n_samples, 3, 1, n_meshpoints) — channels [mesh_a, x_coords, y_coords].
  - output_all: (n_samples, 1, 1, n_meshpoints) — mesh_u (solution).
  - bcs_all: (n_samples,) — boundary condition values.
  - mesh_coords_one: (n_meshpoints, 2) — one set of collocation points for Circle DNO.
  - mesh_weights: (n_meshpoints,) — quadrature weights.

Also saves a processed npz (by default data_path with _dno.npz suffix) containing
input_all, output_all, bcs, mesh_coords, and mesh_weights (if present).
"""

import numpy as np
import torch
import os
import pdb

def _get_mesh_coords_array(data):
    """Return single (n_meshpoints, 2) array from npz mesh_coords (list or array)."""
    mc = data["mesh_coords"]
    if isinstance(mc, np.ndarray) and mc.ndim == 2:
        return np.asarray(mc, dtype=np.float64)
    if isinstance(mc, (list, np.ndarray)) and len(mc) > 0:
        return np.asarray(mc[0], dtype=np.float64)
    raise ValueError("mesh_coords not found or empty")


def load_and_preprocess(data_path, n=None, save_processed=False, processed_path=None):
    """
    Load helmholtz circle npz and return (input_all, output_all, bcs_all, mesh_coords_one, mesh_weights).

    Data path should point to the raw npz with mesh_a, mesh_u, bcs, mesh_coords
    (and optionally mesh_weights).

    Returns:
      input_all: (n_samples, 4, 1, n_meshpoints) — channels [mesh_a, bcs, x_coords, y_coords].
      output_all: (n_samples, 1, 1, n_meshpoints) — mesh_u (solution).
      bcs_all: (n_samples,) — boundary condition values.
      mesh_coords_one: (n_meshpoints, 2) — one set of collocation points for Circle DNO.
      mesh_weights: (n_meshpoints,) — quadrature weights (or uniform if not in npz).

    If save_processed is True, writes a npz with input_all, output_all, bcs,
    mesh_coords, and mesh_weights so downstream can load mesh_coords.
    """
    # print current path and current working directory
    print(f"Current path: {os.getcwd()}")
    print(f"Current file: {os.path.basename(__file__)}")
    data = np.load(data_path, allow_pickle=True)
    # mesh_a, mesh_u: list of arrays (one per sample) or we need to handle array
    mesh_a = data["mesh_a"]
    mesh_u = data["mesh_u"]
    bcs = data["bcs"]

    n_total = len(mesh_a)
    if n is not None:
        n_total = min(n, n_total)
    mesh_a = mesh_a[:n_total]
    mesh_u = mesh_u[:n_total]
    bcs = bcs[:n_total]


    # (n_meshpoints, 2) — keep one copy for colloc_xy return
    mesh_coords_one = _get_mesh_coords_array(data)
    n_meshpoints = mesh_coords_one.shape[0]

    # (1, 2, n_meshpoints)
    mesh_coords = np.expand_dims(mesh_coords_one.T, axis=0)
    # (n_samples, 2, n_meshpoints)
    mesh_coords = np.repeat(mesh_coords, n_total, axis=0)

    # (n_samples, 1, n_meshpoints)
    input_all = np.expand_dims(mesh_a, axis=1)


    bcs_expanded = np.expand_dims(bcs, axis=1)
    bcs_expanded = np.expand_dims(bcs_expanded, axis=1)
    bcs_expanded = np.repeat(bcs_expanded, n_meshpoints, axis=2)

    # (n_samples, 2, n_meshpoints)
    input_all = np.concatenate([input_all, bcs_expanded], axis=1)

    # (n_samples, 4, n_meshpoints)
    input_all = np.concatenate([input_all, mesh_coords], axis=1)
    # (n_samples, 1, n_meshpoints) — output is solution mesh_u
    output_all = np.expand_dims(mesh_u, axis=1)

    # For train_dno: it expects 4D (batch, d_in, s1, s2). Use (1, n_meshpoints) as spatial.
    input_all = np.expand_dims(input_all, axis=2)   # (n_samples, 2, 1, n_meshpoints)
    output_all = np.expand_dims(output_all, axis=2) # (n_samples, 1, 1, n_meshpoints)

    
    mesh_weights = None
    if "mesh_weights" in data:
        # (n_meshpoints,)
        mesh_weights = np.asarray(data["mesh_weights"], dtype=np.float64)
    if mesh_weights is None:
        mesh_weights = np.ones(n_meshpoints, dtype=np.float64) / n_meshpoints


    if save_processed:
        out_path = processed_path
        if out_path is None:
            base, ext = os.path.splitext(data_path)
            out_path = base + "_dno.npz"
        save_dict = {
            "input_all": input_all,
            "output_all": output_all,
            "bcs": bcs,
            "mesh_coords": mesh_coords,
        }
        
        save_dict["mesh_weights"] = mesh_weights
        np.savez(out_path, **save_dict)
        print(f"Saved processed DNO data to {out_path} (mesh_coords: {mesh_coords.shape})")


    # Return torch tensors (float32, CPU); train_dno will move to device as needed
    input_all_t = torch.tensor(input_all, dtype=torch.float32)
    output_all_t = torch.tensor(output_all, dtype=torch.float32)
    bcs_t = torch.tensor(bcs, dtype=torch.float32)
    mesh_coords_one_t = torch.tensor(mesh_coords_one, dtype=torch.float32)
    mesh_weights_t = torch.tensor(mesh_weights, dtype=torch.float32)


    return input_all_t, output_all_t, bcs_t, mesh_coords_one_t, mesh_weights_t
    # shapes of the tensors:
    # input_all_t: (n_samples, 4, 1, n_meshpoints)
    # output_all_t: (n_samples, 1, 1, n_meshpoints)
    # bcs_t: (n_samples,)
    # mesh_coords_one_t: (n_meshpoints, 2)
    # mesh_weights_t: (n_meshpoints,)
