# This script implements supervised learning of one adaptive UNet on multiple cases of
# multi-echo MRI data using patches extracted "on the fly" to improve memory management.
# The model aims to implement an adaptive convolutional approach in the sence that it
# accepts echo times (TE) as an input to modify the convolutional kernels in hope of making
# the network more robust to scan paramters variation and improving the generalization.

# Example commands (run from the package directory):
# CUDA_VISIBLE_DEVICES=2 python train_on_multiple_cases_GPU_final.py
# MAG2MASK_TRAINING_DIR=/data/mag2mask/training CUDA_VISIBLE_DEVICES=2 python train_on_multiple_cases_GPU_final.py
# Each case directory in the training root must contain Data.h5.

#────────────────────────────────────────────────────────────────────────────────
# Import standard libraries and modules
#────────────────────────────────────────────────────────────────────────────────
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

#────────────────────────────────────────────────────────────────────────────────
# Import custom modules for model definition, training, and utilities
#────────────────────────────────────────────────────────────────────────────────
from model.unet import UNet                                                                                           # Single adaptive U-Net architecture
from model.train_network import train_network                                                                       # Handles training and validation
from util.logDatasetSplit import log_dataset_split                                                                  # Logs dataset split information
from util.datasets_multiple_h5_cache import PatchLoaderOnTheFlyFactory as PatchLoaderOnTheFly                       # Dataset loader, optional agumentation (axis-aligned flips, rotations in W-H plane)


def main():
    torch.backends.cudnn.benchmark = True                                                                               # Let cuDNN pick the fastest convolution algorithms for fixed input sizes
    torch.backends.cudnn.deterministic = False                                                                          # Allow non-deterministic cuDNN algorithms when they are faster

    #────────────────────────────────────────────────────────────────────────────────
    # Paths definition
    #────────────────────────────────────────────────────────────────────────────────
    project_directory = Path(__file__).resolve().parent
    parent_directory = str(project_directory)
    training_data_directory = os.environ.get("MAG2MASK_TRAINING_DIR", str(project_directory / "training"))
    weights_directory = str(project_directory / "weights")
    log_directory = str(project_directory / "logs")

    #────────────────────────────────────────────────────────────────────────────────
    # 1) Configuration
    #────────────────────────────────────────────────────────────────────────────────
    # Datasetand training parameters
    patch_size          = (32, 256, 256)                # Patch dimensions as (Depth, Height, Width)
    stride              = ( 4,  32,  32)                # Sliding-window stride as (Depth, Height, Width)
    split_vector        = (.8,  .1,  .1)                # Fraction of cases assigned to (train, validation, test)
    max_subfolders      = None                          # Limit number of case folders; None uses all available cases
    batch_size          = 6                             # Number of patches per batch for training and validation

    num_workers         = 6                             # Number of DataLoader worker processes
    prefetch_factor     = 2                             # Number of batches prefetched per worker
    shuffle             = True                          # Shuffle case folders before train/validation/test splitting
    seed                = 1111                          # Random seed used for reproducible folder shuffling
    train_shuffling     = True                          # Shuffle training batches each epoch
    validation_shuffling = False                        # Keep validation batches in deterministic order
    pin_memory          = torch.cuda.is_available()     # Use pinned host memory for faster CPU-to-GPU transfer when CUDA is available; If True, the data loader will copy Tensors into CUDA pinned memory before returning them, can speed up transfer to GPU
    persistent_workers  = num_workers > 0               # Keep DataLoader workers alive between epochs when multiprocessing is enabled

    train_augmentation  = True                           # Enable augmentation for training dataset, can be set to False if augmentation is not needed
    val_augmentation    = False                            # Enable augmentation for validation dataset, can be set to True if augmentation is needed
    test_augmentation   = False                           # Enable augmentation for testing datasets, can be set to True if augmentation is needed

    angle_range         = (-15, 15)                     # Rotation angle range in degrees for GPU augmentation
    flip_axes           = (0, 1, 2)                     # Axes eligible for random flips: 0=depth, 1=height, 2=width
    flip_prob           = 0.5                           # Probability of flipping each enabled axis independently
    rotate_prob         = 0.25                          # Probability of applying rotation to a training patch; higher probability can result in longer processing time

    input_channels      = 6                             # Number of input channels
    output_channels     = 1                             # Number of output channels predicted by the network
    filters             = [12, 24, 48, 96, 192]         # Number of feature channels at each U-Net level
    level_activations   = {                             # One activation for each encoder/decoder level
        "encoder": ("silu", "silu", "silu", "silu", "silu"),
        "bottleneck": "silu",
        "decoder": ("relu", "relu", "relu", "relu", "relu"),
    }
    level_dropout_rates = {                             # One dropout rate for each encoder/decoder level
        "encoder": (0.0, 0.1, 0.2, 0.25, 0.25),
        "bottleneck": 0.3,
        "decoder": (0.1, 0.1, 0.0, 0.0, 0.0),
    }
    doubleConv          = False                         # Use one convolution per block when False; two per block when True
    finalActivation     = "linear"                      # Output activation; "linear" leaves logits/values unconstrained

    use_multiple_gpus   = True                          # Use DataParallel when multiple CUDA GPUs are visible
    num_epochs          = 100                           # Number of full passes through the training dataset
    learning_rate       = 1e-4                          # Initial Adam optimizer learning rate
    save_best_weight    = True                          # Save weights/checkpoint whenever validation loss improves

    #────────────────────────────────────────────────────────────────────────────────
    # 2) Create datasets using augmented and non-augmented loaders
    #────────────────────────────────────────────────────────────────────────────────
    dataset_training, dataset_validation, dataset_testing = PatchLoaderOnTheFly(
        parent_directory=training_data_directory,
        patch_size=patch_size,
        stride=stride,
        split=split_vector,
        shuffle=shuffle,
        seed=seed,
        train_augmentation=train_augmentation,
        val_augmentation=val_augmentation,
        test_augmentation=test_augmentation,
        max_subfolders=max_subfolders,
        return_metadata=False,
    )

    # Log dataset splits for future reference and analysis
    log_dataset_split(
        dataset_training,
        dataset_validation,
        dataset_testing,
        log_dir=log_directory,
        filename="datasetSplit.log"
    )

    #────────────────────────────────────────────────────────────────────────────────
    # 3) Create data loaders for training and validation datasets
    #────────────────────────────────────────────────────────────────────────────────
    train_loader = DataLoader(
        dataset_training,
        batch_size=batch_size,
        shuffle=train_shuffling,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )

    validation_loader = DataLoader(
        dataset_validation,
        batch_size=batch_size,
        shuffle=validation_shuffling,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers
    )

    #────────────────────────────────────────────────────────────────────────────────
    # 4) Set up the device and model
    #────────────────────────────────────────────────────────────────────────────────

    # Detect if CUDA is available, and how many GPUs
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        device = torch.device("cuda")
    else:
        num_gpus = 0
        device = torch.device("cpu")

    # Instantiate the model
    model = UNet(
        input_channels=input_channels,
        output_channels=output_channels,
        filters=filters,
        level_activations=level_activations,
        level_dropout_rates=level_dropout_rates,
        doubleConv=doubleConv,
        finalActivation=finalActivation,
        channels_to_activate=(0,)
    )

    # Wrap with DataParallel
    if num_gpus >= 2 and use_multiple_gpus:
        print(f"Using {num_gpus} GPUs! Wrapping model with DataParallel.")
        model = nn.DataParallel(model)      # device_ids defaults to all available GPUs

    # Move the model to the device
    model.to(device)


    #────────────────────────────────────────────────────────────────────────────────
    # 5) Train the model
    #────────────────────────────────────────────────────────────────────────────────
    train_network(
        parent_directory,
        model,
        train_loader,
        validation_loader,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        device=device,
        #checkpoint_path=os.path.join(weights_directory, "checkpoint_multi_case.pt"),
        save_best_weight=save_best_weight,
        gpu_augmentation=train_augmentation,
        angle_range=angle_range,
        flip_axes=flip_axes,
        flip_prob=flip_prob,
        rotate_prob=rotate_prob
    )


if __name__ == "__main__":
    main()
