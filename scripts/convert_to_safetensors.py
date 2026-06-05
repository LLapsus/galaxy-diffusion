"""
Convert a .pth checkpoint to .safetensors for safe, portable weight publishing.

The training checkpoints in this project are full dicts, not bare state_dicts.
A diffusion checkpoint, for example, contains:
  - model_state_dict   (the UNet weights)
  - vae_state_dict     (the VAE weights, needed to decode latents)
  - unet_config, vae_config, unet_type   (needed to instantiate the modules)
  - latents_mean, latents_std            (normalisation stats, needed to sample)

safetensors stores a *flat* tensor dict only, so this script splits one .pth into:
  - <stem>.<component>.safetensors   for every  *_state_dict  found
  - <stem>.config.json               for the non-tensor config + small stat tensors
                                     (stat tensors are stored as nested lists)

This keeps everything required to load and use the weights, while the published
assets contain no pickled Python code.

Usage:
  python scripts/convert_to_safetensors.py models/latent_diffusion_galaxy10_xattn_v1.pth
  python scripts/convert_to_safetensors.py models/galaxy10_classifier.pth -o release/
  python scripts/convert_to_safetensors.py models/*.pth -o release/
"""

import argparse
import json
import os

import torch
from safetensors.torch import save_file

# Tensors larger than this (in elements) are not silently dumped into config.json.
MAX_STAT_ELEMS = 4096


def is_state_dict(value):
    """A dict whose values are all tensors."""
    return isinstance(value, dict) and len(value) > 0 and \
        all(torch.is_tensor(v) for v in value.values())


def convert(pth_path, out_dir):
    stem = os.path.splitext(os.path.basename(pth_path))[0]
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)

    if not isinstance(ckpt, dict):
        # Bare state_dict
        ckpt = {"model_state_dict": ckpt}

    config = {}        # non-tensor entries + small stat tensors (as lists)
    written = []

    for key, value in ckpt.items():
        if is_state_dict(value):
            component = key[:-len("_state_dict")] if key.endswith("_state_dict") else key
            out = os.path.join(out_dir, f"{stem}.{component}.safetensors")
            # Ensure contiguous tensors (safetensors requirement)
            tensors = {k: v.contiguous() for k, v in value.items()}
            save_file(tensors, out, metadata={"source": os.path.basename(pth_path),
                                              "component": component})
            written.append((out, len(tensors)))
        elif torch.is_tensor(value):
            if value.numel() <= MAX_STAT_ELEMS:
                config[key] = value.tolist()
            else:
                print(f"  WARNING: tensor '{key}' ({value.numel()} elems) not a state_dict "
                      f"and too large for config.json — skipped.")
        else:
            config[key] = value   # configs, strings, scalars

    cfg_path = os.path.join(out_dir, f"{stem}.config.json")
    with open(cfg_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"{pth_path}")
    for out, n in written:
        print(f"  -> {out}  ({n} tensors)")
    print(f"  -> {cfg_path}  (keys: {sorted(config)})")
    return written


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", help="One or more .pth checkpoint files")
    p.add_argument("-o", "--out_dir", default="release",
                   help="Output directory for the .safetensors / .config.json (default: release/)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for pth in args.checkpoints:
        convert(pth, args.out_dir)


if __name__ == "__main__":
    main()
