#!/usr/bin/env python3
"""Convert one MATLAB case or a directory of case subdirectories to HDF5.

Examples (run from the package directory):
  python generate_h5.py Data.mat Data.h5
  python generate_h5.py --batch mat_cases training
  python generate_h5.py --batch --fine-tune mat_cases finetune
"""

import argparse
import os
from pathlib import Path

import numpy as np

# Compatibility for older h5py with newer numpy.
if not hasattr(np, "typeDict"):
    np.typeDict = np.sctypeDict

import h5py
import scipy.io as sio


def load_mat_file(path, include_mask=True, mask_key=None):
    try:
        return sio.loadmat(path), "scipy"
    except NotImplementedError:
        # MATLAB v7.3 stores arrays in HDF5 with reversed dimension order.
        with h5py.File(path, "r") as source:
            names = ["iField", "TE"]
            if include_mask:
                names.extend([mask_key] if mask_key else ["mask", "Mask"])
            return {name: source[name][()] for name in names if name in source}, "h5py"


def prepare_case(path, fine_tune=False, mask_key=None):
    data, method = load_mat_file(path, include_mask=True, mask_key=mask_key)
    if "iField" not in data or "TE" not in data:
        raise KeyError(f"{path} must contain iField and TE")

    i_field = np.asarray(data["iField"])
    if method == "h5py":
        i_field = i_field.transpose(3, 2, 1, 0)
    if i_field.ndim != 4:
        raise ValueError(f"iField in {path} must have shape [H, W, D, E]")
    if i_field.dtype.fields is not None:
        if not {"real", "imag"} <= set(i_field.dtype.fields):
            raise TypeError(f"Unsupported iField compound fields in {path}")
        i_field = i_field["real"] + 1j * i_field["imag"]

    te = np.asarray(data["TE"], dtype=np.float32).reshape(-1)
    if te.size != i_field.shape[3] or not np.all(np.isfinite(te)):
        raise ValueError(f"TE in {path} must contain one finite value per echo")

    max_val = np.max(np.abs(i_field))
    if not np.isfinite(max_val) or max_val <= 0:
        raise ValueError(f"Cannot normalize iField in {path}: invalid maximum magnitude")
    i_field = i_field / max_val

    mask = None
    selected_key = mask_key or next((name for name in ("mask", "Mask") if name in data), None)
    if mask_key and mask_key not in data:
        raise KeyError(f"Mask variable {mask_key!r} was not found in {path}")
    if fine_tune and selected_key is None:
        raise KeyError(f"{path} needs a mask or Mask array for --fine-tune")
    if selected_key is not None:
        mask = np.asarray(data[selected_key])
        if method == "h5py":
            mask = mask.transpose(2, 1, 0)
        mask = np.squeeze(mask)
        if mask.shape != i_field.shape[:3]:
            raise ValueError(f"Mask shape {mask.shape} does not match iField {i_field.shape[:3]} in {path}")
        if not np.all((mask == 0) | (mask == 1)):
            raise ValueError(f"Mask in {path} must be binary (0 and 1)")

    return i_field, te, mask


def convert_case(source_path, output_path, fine_tune=False, mask_key=None):
    i_field, te, mask = prepare_case(source_path, fine_tune=fine_tune, mask_key=mask_key)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        with h5py.File(temporary_path, "w") as output:
            complex_storage = np.empty(i_field.shape, dtype=[("real", np.float32), ("imag", np.float32)])
            complex_storage["real"] = np.real(i_field).astype(np.float32)
            complex_storage["imag"] = np.imag(i_field).astype(np.float32)
            output.create_dataset("iField", data=complex_storage)
            if mask is not None:
                output.create_dataset("mask", data=mask.astype(np.float32))
            output.create_dataset("TE", data=te)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    print(f"Saved {output_path}")


def find_batch_cases(input_root, output_root):
    if not input_root.is_dir():
        raise NotADirectoryError(f"Batch input must be a directory: {input_root}")
    if output_root.exists() and not output_root.is_dir():
        raise NotADirectoryError(f"Batch output must be a directory: {output_root}")

    cases = []
    skipped = []
    for case_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
        preferred = case_dir / "Data.mat"
        candidates = sorted(case_dir.glob("*.mat"))
        if preferred.is_file():
            source = preferred
        elif len(candidates) == 1:
            source = candidates[0]
        elif not candidates:
            skipped.append(case_dir.name)
            continue
        else:
            raise ValueError(f"Multiple .mat files in {case_dir}; name the case file Data.mat")
        cases.append((source, output_root / case_dir.name / "Data.h5"))
    if not cases:
        raise FileNotFoundError(f"No case subdirectories with .mat files found in {input_root}")
    if skipped:
        print(f"Skipped subdirectories without .mat files: {', '.join(skipped)}")
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input .mat file, or case root with --batch")
    parser.add_argument("output", type=Path, help="Output .h5 file, or output root with --batch")
    parser.add_argument("--batch", action="store_true",
                        help="Convert one .mat file from each immediate case subdirectory")
    parser.add_argument("--fine-tune", action="store_true",
                        help="Require a mask in each .mat file for supervised training")
    parser.add_argument("--mask-key", help="MATLAB mask variable name (default: mask or Mask)")
    args = parser.parse_args(argv)

    if args.batch:
        cases = find_batch_cases(args.input, args.output)
        for source, output in cases:
            convert_case(source, output, fine_tune=args.fine_tune, mask_key=args.mask_key)
        print(f"Converted {len(cases)} cases")
    else:
        if not args.input.is_file():
            parser.error(f"Input .mat file not found: {args.input}")
        convert_case(args.input, args.output, fine_tune=args.fine_tune, mask_key=args.mask_key)


if __name__ == "__main__":
    main()
