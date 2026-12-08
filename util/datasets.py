"""Dataset used to preload magnitude patches for inference."""

import torch
from torch.utils.data import Dataset


class PreloadedPatchDataset(Dataset):
    def __init__(self, image4D, patch_size, coordinates):
        self.coordinates = coordinates
        magnitude = torch.abs(image4D)
        self.patches = []
        for z, y, x in coordinates:
            d, h, w = patch_size
            self.patches.append(magnitude[z:z + d, :, y:y + h, x:x + w])

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        return self.patches[index]
