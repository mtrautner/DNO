#!/usr/bin/env python3
"""
Apply FNO to test data, project onto Dirichlet Laplacian eigenfunctions (circle),
reconstruct, and compute relative L2 error vs true output.

Usage: python apply-projection.py [exp_dir]
  If exp_dir omitted, processes all fno-exp*/ + fno-project-exp*/ with model_dict.pt
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import yaml
from glob import glob
import pdb
from model.fno import FNO2d
from model.utilities_module import LpLossMasked, get_Lap_eigfunc_circle_proj_2d, Lap_eigfunc_sum_circle_2d


def main():

    base = Path(__file__).parent
    exp_dirs = sorted(set(Path(d).resolve() for d in glob(str(base / "fno-exp*/")) + glob(str(base / "fno-project-exp*/"))))
    exp_dirs = [d for d in exp_dirs if (d / "model_dict.pt").exists()]

    if not exp_dirs:
        print("No experiment dirs with model_dict.pt found")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    for exp_dir in exp_dirs:
        exp_name = exp_dir.name
        print(f"\n--- {exp_name} ---")

        # Load config
        config = yaml.safe_load((exp_dir / "config.yml").read_text())
        model_dict = torch.load(exp_dir / "model_dict.pt", map_location="cpu", weights_only=False)

        # Model keys: model0, model1, ...
        model_keys = sorted([k for k in model_dict if isinstance(k, str) and k.startswith("model")],
                           key=lambda k: int(k.replace("model", "") or -1))

        # Load data (module has hyphen, load by path)
        import importlib.util
        mod_path = PROJECT_ROOT / "data-generation/helmholtz-circle/process_data_fno.py"
        spec = importlib.util.spec_from_file_location("process_data_fno", mod_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        load_and_preprocess = mod.load_and_preprocess
        data_path = PROJECT_ROOT / config["data_path"]
        N_train, N_val, N_test = config["N_train"], config["N_val"], config["N_test"]
        N = N_train + N_val + N_test
        inp, out, mask = load_and_preprocess(str(data_path), n=N)
        x_test = torch.tensor(inp[-N_test:], dtype=torch.float32, device=device)
        y_test = torch.tensor(out[-N_test:], dtype=torch.float32, device=device)
        mask = torch.tensor(mask, dtype=torch.float32, device=device)

        # Params
        K = config.get("project_modes", 24)
        radius = config.get("circle_radius", 0.5)
        extent = config.get("circle_extent", 0.5)
        d_in = config["d_in"]
        nx, ny = y_test.shape[-2], y_test.shape[-1]



        model = FNO2d(
            modes1=config["N_modes"],
            modes2=config["N_modes"],
            width=config["width"],
            n_layers=config["N_layers"],
            s_outputspace=(nx, ny),
            d_in=d_in,
            d_out=config["d_out"],
            get_grid=config.get("get_grid", True),
        ).to(device)


        loss_fn = LpLossMasked(mask, size_average=False, reduction=True)
        errors = []

        for model_number in model_keys:
            model.load_state_dict(model_dict[model_number])
            model.eval()

            with torch.no_grad():
                x = x_test
                y_pred = model(x)

                bc = x[:, 1:2]
                v = y_pred - bc
                coef = get_Lap_eigfunc_circle_proj_2d(v, K, K, radius=radius, extent=extent)
                v_recon = Lap_eigfunc_sum_circle_2d(coef, (nx, ny), radius=radius, extent=extent)
                y_recon = v_recon + bc

                err = loss_fn(y_recon, y_test).item() / len(y_test)
                errors.append(err)
                print(f"  {model_number}: {err:.6f}")

        mean_err = np.mean(errors)
        print(f"  Mean: {mean_err:.6f}")

        (exp_dir / "projection_errors.yaml").write_text(yaml.dump({
            "projection_errors_per_run": errors,
            "mean_projection_error": float(mean_err),
            "K": K,
        }, default_flow_style=False, sort_keys=False))


if __name__ == "__main__":
    main()
