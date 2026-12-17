"""Load packed Haas-ja-v1.0-Ternary safetensors weights for inference."""
import json

import torch
from safetensors import safe_open

FORMAT = "haas-ja-redux-v1"
_TERNARY_LUT = ((torch.arange(256, dtype=torch.int32)[:, None] // torch.tensor([1, 3, 9, 27, 81])) % 3 - 1).to(torch.int8)


def expand(code, mode, size):
    if mode == "int8":
        return code
    if mode == "ternary":
        return torch.index_select(_TERNARY_LUT, 0, code.int()).flatten()[:size]
    raise ValueError(f"Unsupported weight mode: {mode}")


def unpack(path, dtype=torch.float32):
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT or "spec" not in meta:
            raise ValueError("Unsupported safetensors format")
        specs = json.loads(meta["spec"])
        vocab = f.get_tensor("vocab").numpy().tobytes()
        for key in f.keys():
            if key.endswith("_scale") or key == "vocab":
                continue
            item = f.get_tensor(key)
            if key in specs:
                kind, width, shape = specs[key]
                scale = f.get_tensor(key + "_scale").float()
                code = expand(item, kind, scale.numel() * width)
                item = (code.reshape(-1, width) * scale[:, None]).reshape(shape)
                if key.startswith("encoder."):
                    item = item.to(dtype)
            state[key] = item
    return state, vocab

