import argparse
import yaml
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp


from anemia.models.segmenter import EyelidSegmenter


class SegmentationDataset(Dataset):
    """Dataset for training U-Net on Eyes-Defy-Anemia masks."""
    def __init__(self, df: pd.DataFrame, img_size: tuple, transform=None):
        # We only use rows that have a valid ground-truth mask path
        self.df = df[df["mask_path"].notna() & (df["mask_path"] != "")].reset_index(drop=True)
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        # Resize mask to match image
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].unsqueeze(0)  # Shape: (1, H, W)
        
        return image, mask


def get_transforms(img_size: tuple):
    train_transform = Compose([
        Resize(img_size[0], img_size[1]),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    return train_transform


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks)
            total_loss += loss.item() * images.size(0)
            
            # Compute intersection over union (IoU) metric
            preds = (torch.sigmoid(outputs) > 0.5).float()
            intersection = (preds * masks).sum(dim=(2, 3))
            union = preds.sum(dim=(2, 3)) + masks.sum(dim=(2, 3)) - intersection
            iou = (intersection + 1e-6) / (union + 1e-6)
            total_iou += iou.mean().item() * images.size(0)

    return total_loss / len(loader.dataset), total_iou / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/segmentation.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Set device (GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = pd.read_csv(cfg["paths"]["master_csv"])
    
    img_size = tuple(cfg["img_size"])
    transforms = get_transforms(img_size)

    train_ds = SegmentationDataset(df[df["split"] == "train"], img_size, transforms)
    val_ds = SegmentationDataset(df[df["split"] == "val"], img_size, transforms)

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

    model = EyelidSegmenter(cfg["model"]["encoder_name"], cfg["model"]["encoder_weights"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = smp.losses.DiceLoss(mode="binary")

    print(f"Training U-Net on {len(train_ds)} annotated eyelid masks...")
    best_iou = 0.0
    checkpoint_dir = Path(cfg["paths"]["checkpoints_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_iou = evaluate(model, val_loader, criterion, device)
        
        print(f"Epoch {epoch:02d}/{cfg['epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), checkpoint_dir / "best_unet.pth")
            print(f"  ✓ New best Val IoU: {best_iou:.4f}! Saved checkpoint.")


if __name__ == "__main__":
    main()
