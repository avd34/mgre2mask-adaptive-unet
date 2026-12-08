#────────────────────────────────────────────────────────────────────────────────
# Import standard libraries and modules
#────────────────────────────────────────────────────────────────────────────────
import os
import json
import torch
import numpy as np
from tqdm import tqdm
import torch.optim as optim
from termcolor import colored
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR
from torch.cuda.amp import autocast, GradScaler


#────────────────────────────────────────────────────────────────────────────────
# Import custom modules for model definition, training, and utilities
#────────────────────────────────────────────────────────────────────────────────
from util.logger import Logger                      # Logger for training progress      
from util.loss_bce_dice import DiceBCELoss          # Combined BCE and Dice loss

def _augmentation_params_from_seed(aug_seed,
                                   angle_range=(-15, 15),
                                   flip_axes=(0, 1, 2),
                                   flip_prob=0.5,
                                   rotate_prob=0.25,
                                   device="cuda"):
    if torch.is_tensor(aug_seed):
        seeds = aug_seed.detach().cpu().numpy().astype(np.uint32)
    else:
        seeds = np.asarray(aug_seed, dtype=np.uint32)

    batch_size = len(seeds)

    flip_depth = np.zeros(batch_size, dtype=np.bool_)
    flip_height = np.zeros(batch_size, dtype=np.bool_)
    flip_width = np.zeros(batch_size, dtype=np.bool_)
    do_rotate = np.zeros(batch_size, dtype=np.bool_)
    angles = np.zeros(batch_size, dtype=np.float32)

    for i, seed in enumerate(seeds):
        rng = np.random.RandomState(int(seed))

        if 0 in flip_axes:
            flip_depth[i] = rng.rand() < flip_prob
        if 1 in flip_axes:
            flip_height[i] = rng.rand() < flip_prob
        if 2 in flip_axes:
            flip_width[i] = rng.rand() < flip_prob

        do_rotate[i] = rng.rand() < rotate_prob
        if do_rotate[i]:
            angles[i] = rng.uniform(angle_range[0], angle_range[1])

    return {
        "flip_depth": torch.from_numpy(flip_depth).to(device=device),
        "flip_height": torch.from_numpy(flip_height).to(device=device),
        "flip_width": torch.from_numpy(flip_width).to(device=device),
        "do_rotate": torch.from_numpy(do_rotate).to(device=device),
        "angles": torch.from_numpy(angles).to(device=device),
    }


def _rotate_one_sample_hw(mag_sample, mask_sample, angle_degrees):
    # mag_sample:  [E, D, H, W]
    # mask_sample: [D, H, W]
    dtype = mag_sample.dtype
    device = mag_sample.device

    e, d, h, w = mag_sample.shape
    angle = angle_degrees * 0.017453292519943295

    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)

    theta = torch.zeros((d, 2, 3), dtype=dtype, device=device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a

    mag_in = mag_sample.permute(1, 0, 2, 3).contiguous()
    mag_grid = F.affine_grid(
        theta,
        size=mag_in.size(),
        align_corners=False
    )
    mag_out = F.grid_sample(
        mag_in,
        mag_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False
    )
    mag_out = mag_out.permute(1, 0, 2, 3).contiguous()

    mask_in = mask_sample.unsqueeze(1).contiguous()
    mask_grid = F.affine_grid(
        theta,
        size=mask_in.size(),
        align_corners=False
    )
    mask_out = F.grid_sample(
        mask_in,
        mask_grid,
        mode="nearest",
        padding_mode="border",
        align_corners=False
    )
    mask_out = mask_out.squeeze(1).contiguous()
    mask_out = (mask_out >= 0.5).to(mask_sample.dtype)

    return mag_out, mask_out


def gpu_augment_batch(mag_patch,
                      mask_patch,
                      aug_seed,
                      angle_range=(-15, 15),
                      flip_axes=(0, 1, 2),
                      flip_prob=0.5,
                      rotate_prob=0.25):
    if rotate_prob <= 0 and flip_prob <= 0:
        return mag_patch, mask_patch

    params = _augmentation_params_from_seed(
        aug_seed=aug_seed,
        angle_range=angle_range,
        flip_axes=flip_axes,
        flip_prob=flip_prob,
        rotate_prob=rotate_prob,
        device=mag_patch.device
    )

    batch_size = mag_patch.shape[0]

    for i in range(batch_size):
        if params["flip_depth"][i]:
            mag_patch[i] = torch.flip(mag_patch[i], dims=[1])
            mask_patch[i] = torch.flip(mask_patch[i], dims=[0])

        if params["flip_height"][i]:
            mag_patch[i] = torch.flip(mag_patch[i], dims=[2])
            mask_patch[i] = torch.flip(mask_patch[i], dims=[1])

        if params["flip_width"][i]:
            mag_patch[i] = torch.flip(mag_patch[i], dims=[3])
            mask_patch[i] = torch.flip(mask_patch[i], dims=[2])

        if params["do_rotate"][i]:
            mag_patch[i], mask_patch[i] = _rotate_one_sample_hw(
                mag_patch[i],
                mask_patch[i],
                params["angles"][i]
            )

    return mag_patch.contiguous(), mask_patch.contiguous()


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def train_network(parent_directory,
                  model,
                  train_loader,
                  train_validation,
                  num_epochs=500,
                  learning_rate=5e-4,
                  device="cuda",
                  checkpoint_path=None,
                  save_best_weight=True,
                  gpu_augmentation=False,
                  angle_range=(-15, 15),
                  flip_axes=(0, 1, 2),
                  flip_prob=0.5,
                  rotate_prob=0.25,
                  weight_filename="weight_multi_case.pt",
                  checkpoint_filename="checkpoint_multi_case.pt",
                  log_folder="logs"):

    device = torch.device(device)
    logger = Logger(log_folder, parent_directory)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = StepLR(optimizer, step_size=100, gamma=0.95)

    use_amp = device.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    start_epoch = 0
    best_val_loss = float("inf")

    loss_BCEDice = DiceBCELoss(
        alpha=0.5,
        sharpness=1.0,
        smooth=1e-6
    ).to(device)

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(colored(f"Loading checkpoint from {checkpoint_path}", "yellow"))
        checkpoint = torch.load(checkpoint_path, map_location=device)

        state_dict = checkpoint["state_dict"]
        # Older checkpoints came from a one-branch DualUNet wrapper. The new
        # training entry point uses that same UNet directly.
        if (state_dict and all(key.startswith("unet1.") for key in state_dict)
                and not any(key.startswith("unet1.") for key in _unwrap_model(model).state_dict())):
            state_dict = {key[len("unet1."):]: value for key, value in state_dict.items()}
        _unwrap_model(model).load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint["optimizer"])

        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("val_loss", float("inf"))

        print(colored(f"Resuming training from epoch {start_epoch + 1}", "yellow"))

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0.0

        train_pbar = tqdm(
            train_loader,
            ncols=80,
            desc=f"Epoch: [{epoch + 1}/{num_epochs}], batch progress"
        )

        for batch_idx, batch in enumerate(train_pbar):
            mag_patch = (
                batch["inputs"]["magnitude"]
                .to(device, non_blocking=True)
                .permute(0, 2, 1, 3, 4)
                .contiguous()
            )
            mask_patch = batch["label"].to(device, non_blocking=True).contiguous()
            TE_vector = batch["TE_vector"].to(device, non_blocking=True)

            if gpu_augmentation:
                if "aug_seed" not in batch:
                    raise KeyError(
                        "gpu_augmentation=True, but batch does not contain "
                        "'aug_seed'. Make sure train_augmentation=True in "
                        "PatchLoaderOnTheFly."
                    )

                mag_patch, mask_patch = gpu_augment_batch(
                    mag_patch=mag_patch,
                    mask_patch=mask_patch,
                    aug_seed=batch["aug_seed"],
                    angle_range=angle_range,
                    flip_axes=flip_axes,
                    flip_prob=flip_prob,
                    rotate_prob=rotate_prob
                )

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=use_amp):
                output_pred = model(mag_patch, TE_vector)
                loss = loss_BCEDice(output_pred, mask_patch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            val_pbar = tqdm(
                train_validation,
                ncols=80,
                desc=f"Epoch: [{epoch + 1}/{num_epochs}], validation"
            )

            for val_batch in val_pbar:
                mag_patch = (
                    val_batch["inputs"]["magnitude"]
                    .to(device, non_blocking=True)
                    .permute(0, 2, 1, 3, 4)
                    .contiguous()
                )
                mask_patch = val_batch["label"].to(device, non_blocking=True).contiguous()
                TE_vector = val_batch["TE_vector"].to(device, non_blocking=True)

                with autocast(enabled=use_amp):
                    output_pred = model(mag_patch, TE_vector)
                    val_batch_loss = loss_BCEDice(output_pred, mask_patch)

                val_loss += val_batch_loss.item()

        avg_val_loss = val_loss / len(train_validation)

        scheduler.step()

        logger.print_and_save(
            f"Epoch: [{epoch + 1}/{num_epochs}], "
            f"Train Loss: {avg_train_loss:.6f}, "
            f"Val Loss: {avg_val_loss:.6f}"
        )

        if avg_val_loss < best_val_loss and save_best_weight:
            best_val_loss = avg_val_loss

            core_model = _unwrap_model(model)
            state_dict = core_model.state_dict()
            config_model = getattr(core_model, "unet1", core_model)
            model_config = config_model.model_config

            weight_path = os.path.join(parent_directory, "weights", weight_filename)
            checkpoint_output_path = os.path.join(parent_directory, "weights", checkpoint_filename)
            os.makedirs(os.path.dirname(weight_path), exist_ok=True)
            os.makedirs(os.path.dirname(checkpoint_output_path), exist_ok=True)

            torch.save(
                state_dict,
                weight_path
            )

            torch.save({
                "state_dict": state_dict,
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "model_config": model_config,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss
            }, checkpoint_output_path)

            # Keep the raw weights format and path unchanged. Inference reads
            # this companion file to reconstruct non-default model settings.
            with open(weight_path + ".config.json",
                      "w", encoding="utf-8") as config_file:
                json.dump(model_config, config_file, indent=2)

            print(colored(
                f"Best model saved at epoch {epoch + 1} "
                f"with Val Loss: {avg_val_loss:.6f}",
                "green"
            ))

    logger.close()
