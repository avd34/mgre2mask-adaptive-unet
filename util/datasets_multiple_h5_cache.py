import os
import random
import warnings
import hashlib

import numpy as np
if not hasattr(np, "typeDict"):
    np.typeDict = np.sctypeDict

import h5py
import torch
from torch.utils.data import Dataset
from termcolor import colored   


def stable_seed(subfolder, coord):
    seed_string = f"{subfolder}_{coord[0]}_{coord[1]}_{coord[2]}"
    return int(hashlib.md5(seed_string.encode("utf-8")).hexdigest()[:8], 16)


class _PatchDatasetOnTheFly(Dataset):
    def __init__(self,
                 parent_directory,
                 patch_size,
                 stride,
                 selected_folders,
                 augmentation=False,
                 return_metadata=True,
                 hdf5_rdcc_nbytes=8 * 1024 ** 2):
        self.parent_directory = parent_directory
        self.patch_size = patch_size
        self.stride = stride
        self.selected_folders = selected_folders
        self.augmentation = augmentation
        self.return_metadata = return_metadata
        self.hdf5_rdcc_nbytes = hdf5_rdcc_nbytes

        self.index_map = self.create_index_map()

    def create_index_map(self):
        index_map = []

        for subfolder in self.selected_folders:
            subfolder_path = os.path.join(self.parent_directory, subfolder)
            coords = self.generate_coordinates_for_patches(subfolder_path)

            for coord in coords:
                index_map.append((subfolder, coord))

        return index_map

    def generate_coordinates_for_patches(self, subfolder_path):
        h5_path = os.path.join(subfolder_path, "Data.h5")

        with h5py.File(h5_path, "r", rdcc_nbytes=self.hdf5_rdcc_nbytes) as hf:
            if "iField_mag" in hf:
                iField_shape = hf["iField_mag"].shape
            elif "iField" in hf:
                iField_shape = hf["iField"].shape
            else:
                raise KeyError(
                    f"Neither 'iField_mag' nor 'iField' found in {h5_path}"
                )
            if "mask" not in hf or "TE" not in hf:
                raise KeyError(f"Training case {h5_path} must contain mask and TE")
            if len(iField_shape) != 4 or hf["mask"].shape != iField_shape[:3]:
                raise ValueError(f"Invalid image or mask shape in {h5_path}")
            if hf["TE"].shape != (iField_shape[3],):
                raise ValueError(f"TE must contain one value per echo in {h5_path}")

        d, h, w = self.patch_size
        height, width, depth, _ = iField_shape

        if d > depth or h > height or w > width:
            raise ValueError(
                f"Patch size {self.patch_size} is larger than data shape "
                f"[D, H, W] = [{depth}, {height}, {width}] in {h5_path}"
            )

        coords = []

        for z in range(0, depth - d + 1, self.stride[0]):
            for y in range(0, height - h + 1, self.stride[1]):
                for x in range(0, width - w + 1, self.stride[2]):
                    coords.append((z, y, x))

        return coords

    def load_image_patch(self, subfolder, filename, coord):
        filepath = os.path.join(self.parent_directory, subfolder, filename)

        z, y, x = coord
        d, h, w = self.patch_size

        with h5py.File(filepath, "r", rdcc_nbytes=self.hdf5_rdcc_nbytes) as hf:
            if "mask" not in hf:
                raise KeyError(f"'mask' not found in {filepath}")
            if "TE" not in hf:
                raise KeyError(f"'TE' not found in {filepath}")

            patch_slice = (slice(y, y + h), slice(x, x + w), slice(z, z + d), slice(None))
            if "iField_mag" in hf:
                mag_np = hf["iField_mag"][patch_slice]
            elif "iField" in hf:
                field_np = hf["iField"][patch_slice]
                if field_np.dtype.fields is not None:
                    fields = field_np.dtype.fields
                    if "real" in fields and "imag" in fields:
                        real, imag = field_np["real"], field_np["imag"]
                    elif "r" in fields and "i" in fields:
                        real, imag = field_np["r"], field_np["i"]
                    else:
                        raise TypeError(f"Unsupported complex iField storage in {filepath}")
                    mag_np = np.hypot(real, imag)
                else:
                    mag_np = np.abs(field_np)
                mag_np = mag_np.astype(np.float32, copy=False)
            else:
                raise KeyError(f"Neither 'iField_mag' nor 'iField' found in {filepath}")
            mask_np = hf["mask"][y:y + h, x:x + w, z:z + d]
            TE_np = hf["TE"][:]

        patch_mag = (
            torch.from_numpy(mag_np)
            .permute(2, 3, 0, 1)
            .float()
            .contiguous()
        )

        patch_mask = (
            torch.from_numpy(mask_np)
            .permute(2, 0, 1)
            .float()
            .contiguous()
        )

        TE_tensor = torch.from_numpy(TE_np).float().contiguous()

        return patch_mag, patch_mask, TE_tensor

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        subfolder, coord = self.index_map[idx]

        patch_mag, patch_mask, TE = self.load_image_patch(
            subfolder=subfolder,
            filename="Data.h5",
            coord=coord
        )

        sample = {
            "inputs": {
                "magnitude": patch_mag
            },
            "label": patch_mask,
            "TE_vector": TE
        }

        if self.augmentation:
            sample["aug_seed"] = stable_seed(subfolder, coord)

        if self.return_metadata:
            filepath = os.path.join(
                self.parent_directory,
                subfolder,
                "Data.h5"
            )

            sample.update({
                "subfolder": subfolder,
                "coordinates": coord,
                "filenames": {
                    "magnitude": filepath,
                    "TE": filepath,
                    "mask": filepath
                }
            })

        return sample


def PatchLoaderOnTheFly(parent_directory,
                        patch_size,
                        stride,
                        split=(0.8, 0.1, 0.1),
                        shuffle=False,
                        seed=None,
                        train_augmentation=False,
                        val_augmentation=False,
                        test_augmentation=False,
                        max_subfolders=None,
                        return_metadata=True,
                        hdf5_rdcc_nbytes=8 * 1024 ** 2):
    assert abs(sum(split) - 1.0) < 1e-6, "Split vector must sum to 1."

    all_subfolders = sorted([
        f for f in os.listdir(parent_directory)
        if os.path.isdir(os.path.join(parent_directory, f))
    ])

    if max_subfolders is not None:
        if max_subfolders > len(all_subfolders):
            warnings.warn(
                f"Requested max_subfolders={max_subfolders} exceeds available "
                f"{len(all_subfolders)}; using {len(all_subfolders)} instead."
            )
            max_subfolders = len(all_subfolders)

        all_subfolders = all_subfolders[:max_subfolders]

    if shuffle:
        if seed is None:
            seed = random.randint(0, 10 ** 6)

        rng = random.Random(seed)
        rng.shuffle(all_subfolders)

        print(colored(
            f"[INFO] Shuffling input folders before train/val/test split "
            f"(seed = {seed})",
            "yellow"
        ))

    n_total = len(all_subfolders)
    n_train = int(split[0] * n_total)
    n_val = int(split[1] * n_total)

    train_folders = all_subfolders[:n_train]
    val_folders = all_subfolders[n_train:n_train + n_val]
    test_folders = all_subfolders[n_train + n_val:]

    total = len(all_subfolders)
    print(colored(
        f"[INFO] Total cases: {total} | "
        f"Train: {len(train_folders)} | "
        f"Val: {len(val_folders)} | "
        f"Test: {len(test_folders)}",
        "cyan"
    )) 

    common_kwargs = dict(
        parent_directory=parent_directory,
        patch_size=patch_size,
        stride=stride,
        return_metadata=return_metadata,
        hdf5_rdcc_nbytes=hdf5_rdcc_nbytes
    )

    dataset_train = _PatchDatasetOnTheFly(
        selected_folders=train_folders,
        augmentation=train_augmentation,
        **common_kwargs
    )

    dataset_val = _PatchDatasetOnTheFly(
        selected_folders=val_folders,
        augmentation=val_augmentation,
        **common_kwargs
    )

    dataset_test = _PatchDatasetOnTheFly(
        selected_folders=test_folders,
        augmentation=test_augmentation,
        **common_kwargs
    )

    print(colored(
        f"[INFO] Patch counts | "
        f"Train: {len(dataset_train)} | "
        f"Val: {len(dataset_val)} | "
        f"Test: {len(dataset_test)}",
        "cyan"
    ))      

    return dataset_train, dataset_val, dataset_test


PatchLoaderOnTheFlyFactory = PatchLoaderOnTheFly

__all__ = [
    "PatchLoaderOnTheFly",
    "PatchLoaderOnTheFlyFactory",
    "_PatchDatasetOnTheFly"
]
