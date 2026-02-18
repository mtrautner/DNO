#!/usr/bin/env python3
"""Load model_dict.pt (possibly saved on CUDA) and save a CPU version as model_dict_cpu.pt."""

import os
import torch

script_dir = os.path.dirname(os.path.abspath(__file__))
path_in = os.path.join(script_dir, "model_dict.pt")
path_out = os.path.join(script_dir, "model_dict_cpu.pt")

state = torch.load(path_in, map_location="cpu", weights_only=False)
torch.save(state, path_out)
print(f"Saved CPU version to {path_out}")
