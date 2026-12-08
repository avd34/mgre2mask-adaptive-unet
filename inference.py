#!/usr/bin/env python3

# Example calls:
# Base weights - python inference.py data/case/Data.h5 --weights weights/weight_multi_case.pt -o results/case_base.mat
# Fine-tuned weights - python inference.py data/case/Data.h5 --weights weights/weight_finetune.pt -o results/case_finetuned.mat
# CPU - python inference.py data/case/Data.h5 -o results/case_cpu.mat --cpu


import os
import json
import argparse
import numpy as np

# Compatibility for older h5py/scipy stacks that expect np.typeDict.
if not hasattr(np, "typeDict"):
    np.typeDict = np.sctypeDict

import h5py
import torch
import scipy.io as sio
from tqdm import tqdm
from termcolor import colored
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from util.datasets import PreloadedPatchDataset
from model.unet import UNet


def generate_inference_coordinates(image_size, patch_size, stride):
    """Include the final patch on each axis so every voxel is covered."""
    starts = []
    for size, patch, step in zip(image_size, patch_size, stride):
        if patch > size or step <= 0:
            raise ValueError(f"Invalid patch size {patch} or stride {step} for dimension {size}")
        axis_starts = list(range(0, size - patch + 1, step))
        if axis_starts[-1] != size - patch:
            axis_starts.append(size - patch)
        starts.append(axis_starts)
    return [(z, y, x) for z in starts[0] for y in starts[1] for x in starts[2]]


parent_directory = os.path.dirname(os.path.abspath(__file__))
default_weights = os.path.join(parent_directory, "weights/weight_multi_case.pt")
default_output = os.path.join(parent_directory, "results/inference_reconstructed.mat")


parser = argparse.ArgumentParser(
    description="Run mag2mask inference on one Data.h5 file."
)
parser.add_argument("data_path", help="Path to input Data.h5 file")
parser.add_argument(
    "-o", "--output",
    default=default_output,
    help=f"Path to output .mat file; default: {default_output}"
)
parser.add_argument(
    "--weights",
    default=default_weights,
    help=f"Path to trained weights; default: {default_weights}"
)
parser.add_argument(
    "-cpu", "--cpu",
    action="store_true",
    help="Run inference and reconstruction fully on CPU"
)
args = parser.parse_args()


patch_size = (16, 128, 128)                                                # Patch dimensions as (Depth, Height, Width)
stride = (4, 32, 32)                                                       # Sliding-window stride as (Depth, Height, Width)

batch_size = 8                                                             # Number of patches processed per inference batch
num_workers = 2                                                            # Number of DataLoader worker processes


data_path = os.path.abspath(args.data_path)
output_matfile = os.path.abspath(args.output)
weights_path = os.path.abspath(args.weights)

os.makedirs(os.path.dirname(output_matfile), exist_ok=True)


# Select CPU when requested; otherwise use CUDA if available.
if args.cpu:
    device = torch.device("cpu")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    torch.backends.cudnn.benchmark = True                                  # Let cuDNN optimize for fixed input sizes
    dev_name = f"{torch.cuda.get_device_name(0)} (CUDA:{torch.cuda.current_device()})"
    print(colored("Using GPU:  ", "white") + colored(dev_name, "yellow"), flush=True)
else:
    print(colored("Using CPU", "white"), flush=True)


print(f"Input data: {data_path}", flush=True)
print(f"Weights:    {weights_path}", flush=True)
print(f"Output:     {output_matfile}", flush=True)


# Load complex MRI data and echo times.
try:
    with h5py.File(data_path, "r") as f:
        iField_np = f["iField"][()]
        TE_np = f["TE"][()]
except Exception as e:
    raise RuntimeError(f"Failed to load iField/TE from {data_path}: {e}")

print("Raw iField shape:", iField_np.shape, flush=True)
print("Raw TE shape:", TE_np.squeeze().shape, flush=True)

# Handle either native complex dtype or HDF5 compound {real, imag} storage.
if np.iscomplexobj(iField_np):
    pass
elif isinstance(iField_np.dtype, np.dtype) and iField_np.dtype.fields is not None:
    iField_np = iField_np["real"] + 1j * iField_np["imag"]
else:
    raise TypeError("iField data format not recognized as complex or compound type.")

# Normalize by global magnitude maximum, matching training/inference scale expectations.
abs_iField = np.abs(iField_np)
max_abs = abs_iField.max()
if max_abs == 0:
    raise ValueError("Cannot normalize iField because max(abs(iField)) is zero.")

iField_np = iField_np / max_abs

# Input HDF5 layout is [H, W, D, E]. Model/dataset layout is [D, E, H, W].
iField = torch.tensor(iField_np, dtype=torch.complex64).permute(2, 3, 0, 1).contiguous()
D, E, H, W = iField.shape

print(f"iField tensor shape (D, E, H, W): ({D}, {E}, {H}, {W})", flush=True)

TE = torch.tensor(TE_np, dtype=torch.float32).reshape(-1).to(device)
if TE.numel() != E:
    raise ValueError(f"Data has {E} echoes, but TE contains {TE.numel()} values")


print("Patch size:", patch_size, "| Stride:", stride, flush=True)

coordinates = generate_inference_coordinates((D, H, W), patch_size, stride)

print("Number of patches:", len(coordinates), flush=True)

dataset = PreloadedPatchDataset(iField, patch_size, coordinates)

test_loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=False,                                                       # Preserve coordinate order for reconstruction
    pin_memory=(device.type == "cuda"),                                  # Use pinned host memory for faster CPU-to-GPU transfer
    num_workers=num_workers,
    persistent_workers=(num_workers > 0)                                 # Keep workers alive while iterating over batches
)


raw = torch.load(weights_path, map_location=device)
model_config = {
    "input_channels": E,
    "output_channels": 1,
    "filters": [12, 24, 48, 96, 192],
    "doubleConv": False,
    "channels_to_activate": (0,),
}
saved_config = raw.get("model_config")
if saved_config is None:
    config_path = weights_path + ".config.json"
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as config_file:
            saved_config = json.load(config_file)
model_config.update(saved_config or {})
if model_config["input_channels"] != E:
    raise ValueError(f"Weights expect {model_config['input_channels']} echoes, but data has {E}")

model = UNet(**model_config)

# Support raw weights and both checkpoint formats.
state_dict = raw.get("state_dict", raw.get("model_state_dict", raw))

# Strip DataParallel and legacy one-branch wrapper prefixes.
new_state_dict = {}
for k, v in state_dict.items():
    if k.startswith("module."):
        k = k[len("module."):]
    if k.startswith("unet1."):
        k = k[len("unet1."):]
    new_state_dict[k] = v

model.load_state_dict(new_state_dict)
model.to(device)
model.eval()


print(f"Allocating reconstruction buffers on {device}...", flush=True)

# Accumulate overlapping patch predictions directly into the full output volume.
reconstructed_sum = torch.zeros((D, 1, H, W), dtype=torch.float32, device=device)
reconstructed_count = torch.zeros((D, 1, H, W), dtype=torch.float32, device=device)

patch_idx = 0
use_amp = device.type == "cuda"                                           # Use FP16 autocast only on CUDA

print("Starting inference...", flush=True)

with torch.no_grad():
    for mag_patch in tqdm(test_loader, desc="Batch progress", ncols=80):
        B = mag_patch.size(0)

        # Dataset returns [B, D, E, H, W]; model expects [B, E, D, H, W].
        mag_patch = (
            mag_patch
            .to(device, non_blocking=(device.type == "cuda"))
            .permute(0, 2, 1, 3, 4)
            .contiguous()
        )

        # Reuse the same TE vector for every patch in the batch without allocating copies.
        TE_batch = TE.unsqueeze(0).expand(B, -1)

        with autocast(enabled=use_amp):
            output_pred = model(mag_patch, TE_batch)

        output_pred = output_pred.float()

        for b in range(B):
            z, y, x = coordinates[patch_idx]
            d, h, w = patch_size

            # Model output: [1, D, H, W] -> reconstruction layout: [D, 1, H, W].
            patch_pred = output_pred[b].permute(1, 0, 2, 3).contiguous()

            reconstructed_sum[z:z + d, :, y:y + h, x:x + w] += patch_pred
            reconstructed_count[z:z + d, :, y:y + h, x:x + w] += 1.0

            patch_idx += 1

print("Finished batch processing.", flush=True)
print("Normalizing overlapping patch predictions...", flush=True)

# Average predictions in overlapping regions.
reconstructed_output = reconstructed_sum / torch.clamp(reconstructed_count, min=1.0)

if reconstructed_output.device.type != "cpu":
    print("Moving reconstruction to CPU...", flush=True)
    reconstructed_output = reconstructed_output.cpu()

reconstructed_output = reconstructed_output.numpy()

print("Reconstruction shape:", reconstructed_output.shape, flush=True)


print("Reshaping into original dimensions and saving...", flush=True)

# Reconstruction layout [D, 1, H, W] -> MATLAB-friendly [H, W, D].
arr = reconstructed_output.transpose((2, 3, 0, 1))
arr = np.squeeze(arr, axis=3)
# Binarize reconstruction at threshold 0.
Mask = (arr > 0).astype(np.float32)

# Zero first and last slice along each dimension.
Mask[0, :, :] = 0
Mask[-1, :, :] = 0

Mask[:, 0, :] = 0
Mask[:, -1, :] = 0

Mask[:, :, 0] = 0
Mask[:, :, -1] = 0

sio.savemat(output_matfile, {"reconstructed": arr, "Mask": Mask})

print(f"Inference finished. Saved to {output_matfile}", flush=True)
