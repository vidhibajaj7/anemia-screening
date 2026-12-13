import argparse
import yaml
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from albumentations import Compose, Resize, Normalize, HorizontalFlip, RandomBrightnessContrast
from albumentations.pytorch import ToTensorV2

from anemia.models.classifier import MultiTaskResNet


class EyelidCropDataset(Dataset):
    """Loads images and crops them to the segmented eyelid boundaries for training."""
    def __init__(self, df: pd.DataFrame, img_size: tuple, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = cv2.imread(row["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # If mask path is valid, we crop to the bounding box of the conjunctiva!
        if isinstance(row.get("mask_path"), str) and len(row["mask_path"]) > 0:
            mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.max() > 0:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                y_indices, x_indices = np.where(mask > 0)
                if len(y_indices) > 0 and len(x_indices) > 0:
                    ymin, ymax = y_indices.min(), y_indices.max()
                    xmin, xmax = x_indices.min(), x_indices.max()
                    # Crop image to conjunctiva bounding box
                    image = image[ymin:ymax, xmin:xmax]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]

        hb = float(row["hb_gdL"])
        anemic = float(row["anemic"])
        
        return image, torch.tensor([anemic], dtype=torch.float32), torch.tensor([hb], dtype=torch.float32)


def get_transforms(img_size: tuple, is_train: bool):
    if is_train:
        return Compose([
            Resize(img_size[0], img_size[1]),
            HorizontalFlip(p=0.5),
            RandomBrightnessContrast(p=0.2),
            Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return Compose([
            Resize(img_size[0], img_size[1]),
            Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])


def train_one_epoch(model, loader, optimizer, clf_criterion, reg_criterion, device):
    model.train()
    total_clf_loss = 0.0
    total_reg_loss = 0.0
    for images, targets_clf, targets_reg in loader:
        images = images.to(device)
        targets_clf = targets_clf.to(device)
        targets_reg = targets_reg.to(device)

        optimizer.zero_grad()
        logits, reg_out = model(images)

        loss_clf = clf_criterion(logits, targets_clf)
        loss_reg = reg_criterion(reg_out, targets_reg)
        
        # Combined Loss (Balanced weighting)
        loss = loss_clf + 0.1 * loss_reg
        loss.backward()
        optimizer.step()

        total_clf_loss += loss_clf.item() * images.size(0)
        total_reg_loss += loss_reg.item() * images.size(0)

    return total_clf_loss / len(loader.dataset), total_reg_loss / len(loader.dataset)


def evaluate(model, loader, clf_criterion, reg_criterion, device):
    model.eval()
    total_clf_loss = 0.0
    total_reg_loss = 0.0
    preds_clf = []
    actuals_clf = []
    with torch.no_grad():
        for images, targets_clf, targets_reg in loader:
            images = images.to(device)
            targets_clf = targets_clf.to(device)
            targets_reg = targets_reg.to(device)

            logits, reg_out = model(images)

            loss_clf = clf_criterion(logits, targets_clf)
            loss_reg = reg_criterion(reg_out, targets_reg)

            total_clf_loss += loss_clf.item() * images.size(0)
            total_reg_loss += loss_reg.item() * images.size(0)

    return total_clf_loss / len(loader.dataset), total_reg_loss / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/resnet_baseline.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = pd.read_csv(cfg["paths"]["master_csv"])
    img_size = tuple(cfg["img_size"])

    train_ds = EyelidCropDataset(df[df["split"] == "train"], img_size, get_transforms(img_size, is_train=True))
    val_ds = EyelidCropDataset(df[df["split"] == "val"], img_size, get_transforms(img_size, is_train=False))

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

    model = MultiTaskResNet(cfg["model"]["backbone_name"], cfg["model"]["pretrained"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    
    clf_criterion = nn.BCEWithLogitsLoss()
    reg_criterion = nn.L1Loss()  # Mean Absolute Error (MAE) for Hemoglobin

    checkpoint_dir = Path(cfg["paths"]["checkpoints_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training Multi-Task ResNet on {len(train_ds)} cropped eyelid images...")
    best_loss = float("inf")

    for epoch in range(1, cfg["epochs"] + 1):
        train_clf_l, train_reg_l = train_one_epoch(model, train_loader, optimizer, clf_criterion, reg_criterion, device)
        val_clf_l, val_reg_l = evaluate(model, val_loader, clf_criterion, reg_criterion, device)
        
        combined_val_loss = val_clf_l + 0.1 * val_reg_l
        print(f"Epoch {epoch:02d}/{cfg['epochs']} | Train Clf Loss: {train_clf_l:.4f}, Reg (MAE) Loss: {train_reg_l:.4f} | Val Clf Loss: {val_clf_l:.4f}, Reg (MAE) Loss: {val_reg_l:.4f}")

        if combined_val_loss < best_loss:
            best_loss = combined_val_loss
            torch.save(model.state_dict(), checkpoint_dir / "best_deep_model.pth")
            print(f"  ✓ Saved best model weights to -> {checkpoint_dir / 'best_deep_model.pth'}")


if __name__ == "__main__":
    main()
