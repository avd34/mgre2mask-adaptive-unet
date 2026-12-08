import torch
import torch.nn as nn

class DiceBCELoss(nn.Module):
    """
    Combined Dice + BCE loss for binary segmentation, with optional “sharpness”
    in the Dice term.

    Loss = α * BCEWithLogitsLoss(logits, targets)  +  (1 − α) * DiceLoss(sigmoid(sharpness·logits), targets)

    This version automatically unsqueezes `targets` when they come in as 4D
    ([B, D, H, W] or [B, H, W]) so that BCE and Dice see a channel dimension.
    """

    def __init__(self, alpha: float = 0.5, sharpness: float = 1.0, smooth: float = 1e-6):
        """
        Args:
            alpha      (float): weight for the BCE term (0 ≤ α ≤ 1).
            sharpness  (float): multiplier inside the sigmoid for Dice. If 1.0, standard sigmoid.
                                Larger → steeper transition. 
            smooth     (float): small constant to avoid zero‐division in Dice.
        """
        super().__init__()
        self.alpha = alpha
        self.sharpness = sharpness
        self.smooth = smooth
        self.bce_fn = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  torch.Tensor of shape [B, 1, *] (e.g. [B,1,H,W] or [B,1,D,H,W]),
                     raw network outputs (no sigmoid).
            targets: torch.Tensor of shape 
                       - [B, *]      (e.g. [B, H, W] or [B, D, H, W]), or 
                       - [B, 1, *]   (already with channel dim).
                     Values should be {0,1}.

        Returns:
            loss: scalar torch.Tensor = α * BCE + (1 − α) * DiceLoss,
                  where DiceLoss uses sigmoid(sharpness·logits).
        """
        # ----- 0) Ensure `targets` has a channel dimension of size 1 -----
        # If targets is 4D (B, D, H, W) or (B, H, W), unsqueeze to (B,1,D,H,W) or (B,1,H,W).
        if targets.dim() == logits.dim() - 1:
            # e.g. logits is 5D and targets is 4D, or logits is 4D and targets is 3D
            targets = targets.unsqueeze(1)

        # Now both have shape [B,1,...]

        # ----- 1) BCE term on raw logits -----
        bce_loss = self.bce_fn(logits, targets)

        # ----- 2) Dice term on “sharpened” probabilities -----
        if self.sharpness != 1.0:
            probs = torch.sigmoid(self.sharpness * logits)
        else:
            probs = torch.sigmoid(logits)

        # Flatten per sample
        B = probs.size(0)
        probs_flat   = probs.view(B, -1)
        targets_flat = targets.view(B, -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)       # [B]
        sums         = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)  # [B]
        dice_score   = (2.0 * intersection + self.smooth) / (sums + self.smooth)  # [B]
        dice_loss    = 1.0 - dice_score                              # [B]
        dice_loss    = dice_loss.mean()                              # scalar

        # ----- 3) Combine BCE + Dice -----
        loss = self.alpha * bce_loss + (1.0 - self.alpha) * dice_loss
        return loss
