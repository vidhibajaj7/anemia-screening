import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class EyelidSegmenter(nn.Module):
    """
    U-Net segmentation model with a ResNet18 backbone
    to segment the palpebral conjunctiva region.
    """
    def __init__(self, encoder_name: str = "resnet18", encoder_weights: str = "imagenet"):
        super().__init__()
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=1,  # Binary segmentation mask
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
