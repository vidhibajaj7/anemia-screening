import torch
import torch.nn as nn
import torchvision.models as models


class MultiTaskResNet(nn.Module):
    """
    Multi-task ResNet model that takes an eyelid crop and predicts:
    1. Anemia classification (probability)
    2. Hemoglobin level (regression value in g/dL)
    """
    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True):
        super().__init__()
        # Load backbone
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        
        # Extract features size
        num_features = self.backbone.fc.in_features
        # Remove original fully connected layer
        self.backbone.fc = nn.Identity()

        # Task-Specific Heads
        # 1. Classification Head (Anemia prediction)
        self.clf_head = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)  # Outputs logits for binary classification
        )

        # 2. Regression Head (Hemoglobin level prediction)
        self.reg_head = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)  # Outputs single continuous value
        )

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        cls_logits = self.clf_head(features)
        reg_outputs = self.reg_head(features)
        return cls_logits, reg_outputs
