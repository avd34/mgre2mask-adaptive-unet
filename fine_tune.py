"""Fine-tune the pretrained segmentation UNet on finetune/<case>/Data.h5.

Each case file must contain iField [H, W, D, E] (or iField_mag),
mask [H, W, D], and TE [E].

Example (run from the package directory):
  CUDA_VISIBLE_DEVICES=2 python fine_tune.py --data-dir finetune --pretrained weights/checkpoint_multi_case.pt --epochs 50 --learning-rate 1e-5 --batch-size 2
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

if not hasattr(np, "typeDict"):
    np.typeDict = np.sctypeDict

import h5py
import torch
from torch import nn
from torch.utils.data import DataLoader

from model.unet import UNet
from model.train_network import train_network
from util.datasets_multiple_h5_cache import _PatchDatasetOnTheFly


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_DIR / "weights" / "checkpoint_multi_case.pt"
DEFAULT_WEIGHTS = PROJECT_DIR / "weights" / "weight_multi_case.pt"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "finetune",
                        help="Directory containing one subdirectory per new case")
    parser.add_argument("--pretrained", type=Path,
                        default=DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.exists() else DEFAULT_WEIGHTS,
                        help="Base checkpoint or raw weights to fine-tune")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--patch-size", type=int, nargs=3, default=(32, 256, 256),
                        metavar=("D", "H", "W"))
    parser.add_argument("--stride", type=int, nargs=3, default=(4, 32, 32),
                        metavar=("D", "H", "W"))
    parser.add_argument("--no-gpu-augmentation", action="store_true",
                        help="Disable the flips and rotations used by the baseline trainer")
    return parser.parse_args()


def load_pretrained(path):
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {path}")
    saved = torch.load(path, map_location="cpu")
    if not isinstance(saved, dict):
        raise TypeError(f"Expected a state dictionary or checkpoint in {path}")

    state_dict = saved.get("state_dict", saved.get("model_state_dict", saved))
    if not state_dict:
        raise ValueError(f"No model weights found in {path}")

    config = saved.get("model_config")
    if config is None:
        config_path = Path(str(path) + ".config.json")
        if config_path.is_file():
            with config_path.open(encoding="utf-8") as config_file:
                config = json.load(config_file)

    clean_state = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        if key.startswith("unet1."):
            key = key[len("unet1."):]
        clean_state[key] = value
    return clean_state, config or {}


def validate_cases(data_dir, patch_size, expected_echoes):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Fine-tuning directory not found: {data_dir}")
    cases = sorted(case.name for case in data_dir.iterdir() if case.is_dir())
    if len(cases) < 2:
        raise ValueError(f"Need at least two case subdirectories in {data_dir} for a case-level validation split")

    for case in cases:
        path = data_dir / case / "Data.h5"
        if not path.is_file():
            raise FileNotFoundError(f"Expected case file: {path}")
        with h5py.File(path, "r") as hf:
            missing = {"mask", "TE"} - set(hf.keys())
            if missing:
                raise KeyError(f"{path} is missing datasets: {sorted(missing)}")
            if "iField_mag" in hf:
                mag_shape = hf["iField_mag"].shape
            elif "iField" in hf:
                mag_shape = hf["iField"].shape
            else:
                raise KeyError(f"{path} needs iField_mag or iField")
            mask_shape = hf["mask"].shape
            te_shape = hf["TE"].shape
            if len(mag_shape) != 4 or mask_shape != mag_shape[:3]:
                raise ValueError(f"Invalid magnitude or mask shape in {path}: {mag_shape}, {mask_shape}")
            if te_shape != (expected_echoes,) or mag_shape[3] != expected_echoes:
                raise ValueError(f"Expected {expected_echoes} echoes and TE values in {path}; got {mag_shape}, {te_shape}")
            if any(patch > dim for patch, dim in zip(patch_size, (mag_shape[2], mag_shape[0], mag_shape[1]))):
                raise ValueError(f"Patch size {patch_size} exceeds the volume in {path}: {mag_shape}")
    return cases


def split_cases(cases, validation_fraction, seed):
    if not 0 < validation_fraction < 1:
        raise ValueError("--validation-fraction must be between 0 and 1")
    shuffled = list(cases)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, min(len(shuffled) - 1, round(len(shuffled) * validation_fraction)))
    return shuffled[validation_count:], shuffled[:validation_count]


def make_loader(dataset, batch_size, num_workers, shuffle, pin_memory):
    options = dict(batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                   pin_memory=pin_memory)
    if num_workers > 0:
        options.update(prefetch_factor=2, persistent_workers=True)
    return DataLoader(dataset, **options)


def main():
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("Epochs and batch size must be positive; workers cannot be negative")
    if args.learning_rate <= 0 or any(value <= 0 for value in (*args.patch_size, *args.stride)):
        raise ValueError("Learning rate, patch dimensions, and stride dimensions must be positive")

    state_dict, saved_config = load_pretrained(args.pretrained)
    model_config = {
        "input_channels": 6,
        "output_channels": 1,
        "filters": (12, 24, 48, 96, 192),
        "doubleConv": False,
        "finalActivation": "linear",
        "channels_to_activate": (0,),
    }
    model_config.update(saved_config)
    if model_config["output_channels"] != 1:
        raise ValueError("Fine-tuning requires a one-channel segmentation checkpoint")

    data_dir = args.data_dir.resolve()
    cases = validate_cases(data_dir, args.patch_size, model_config["input_channels"])
    training_cases, validation_cases = split_cases(cases, args.validation_fraction, args.seed)

    common = dict(parent_directory=str(data_dir), patch_size=tuple(args.patch_size),
                  stride=tuple(args.stride), return_metadata=False)
    use_augmentation = not args.no_gpu_augmentation
    training_data = _PatchDatasetOnTheFly(selected_folders=training_cases,
                                         augmentation=use_augmentation, **common)
    validation_data = _PatchDatasetOnTheFly(selected_folders=validation_cases,
                                           augmentation=False, **common)
    if len(training_data) == 0 or len(validation_data) == 0:
        raise ValueError("Training and validation must each contain at least one patch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    train_loader = make_loader(training_data, args.batch_size, args.num_workers, True, pin_memory)
    validation_loader = make_loader(validation_data, args.batch_size, args.num_workers, False, pin_memory)

    model = UNet(**model_config)
    model.load_state_dict(state_dict, strict=True)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)

    log_dir = PROJECT_DIR / "logs_finetune"
    log_dir.mkdir(exist_ok=True)
    with (log_dir / "datasetSplit.json").open("w", encoding="utf-8") as split_file:
        json.dump({"pretrained": str(args.pretrained.resolve()),
                   "data_dir": str(data_dir), "training_cases": training_cases,
                   "validation_cases": validation_cases, "seed": args.seed}, split_file, indent=2)
    print(f"Training on {len(training_cases)} cases ({len(training_data)} patches); "
          f"validating on {len(validation_cases)} cases ({len(validation_data)} patches)")
    print(f"Loaded pretrained model from {args.pretrained}; starting a fresh optimizer at {args.learning_rate:g}")

    train_network(
        str(PROJECT_DIR), model, train_loader, validation_loader,
        num_epochs=args.epochs, learning_rate=args.learning_rate, device=device,
        save_best_weight=True, gpu_augmentation=use_augmentation,
        angle_range=(-15, 15), flip_axes=(0, 1, 2), flip_prob=0.5, rotate_prob=0.25,
        weight_filename="weight_finetune.pt",
        checkpoint_filename="checkpoint_finetune.pt",
        log_folder="logs_finetune",
    )


if __name__ == "__main__":
    main()
