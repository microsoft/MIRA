# Copyright (c) Microsoft
# Licensed under MIT

import os
from typing import Dict, Optional

import torch


def _read_state_dict(model_path: str) -> Dict[str, torch.Tensor]:
    """Read a checkpoint directory into a flat state dict (CPU tensors)."""
    safetensors_path = os.path.join(model_path, "model.safetensors")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file

        return load_file(safetensors_path)

    bin_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.isfile(bin_path):
        return torch.load(bin_path, map_location="cpu")

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        import json

        from safetensors.torch import load_file

        with open(index_path) as f:
            shard_map = json.load(f)["weight_map"]
        state: Dict[str, torch.Tensor] = {}
        for shard in set(shard_map.values()):
            state.update(load_file(os.path.join(model_path, shard)))
        return state

    raise FileNotFoundError(f"No model.safetensors / pytorch_model.bin found in {model_path}")


def load_pretrained_state_dict(model: torch.nn.Module, model_path: str, verbose: bool = True):
    raw = _read_state_dict(model_path)

    # Match dtype: cast checkpoint tensors to the model's parameter dtype.
    model_dtype = next(model.parameters()).dtype
    raw = {k: (v.to(model_dtype) if v.is_floating_point() else v) for k, v in raw.items()}

    result = model.load_state_dict(raw, strict=False)

    if verbose:
        missing = list(result.missing_keys)
        unexpected = list(result.unexpected_keys)
        print(f"[load_utils] loaded {len(raw)} tensors from {model_path}")
        if missing:
            print(f"[load_utils] missing (newly-initialised) params: {len(missing)}")
            for k in missing[:20]:
                print("   -", k)
        if unexpected:
            print(f"[load_utils] unexpected checkpoint keys: {len(unexpected)}")
            for k in unexpected[:20]:
                print("   +", k)
    return result.missing_keys, result.unexpected_keys