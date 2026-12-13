import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2
import yaml

from anemia.models.segmenter import EyelidSegmenter


def get_transforms(img_size: tuple):
    return Compose([
        Resize(img_size[0], img_size[1]),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/segmentation.yaml")
    parser.add_argument("--num_images", type=int, default=3, help="Number of test images to visualize")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml_safe_load = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load model weights
    model = EyelidSegmenter(cfg["model"]["encoder_name"], encoder_weights=None).to(device)
    model_path = Path(cfg["paths"]["checkpoints_dir"]) / "best_unet.pth"
    
    if not model_path.exists():
        print(f"Could not find trained weights at {model_path}. Please check your training output.")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Loaded best U-Net model checkpoint successfully!")

    # 2. Get test set images
    df = pd.read_csv(cfg["paths"]["master_csv"])
    test_df = df[(df["split"] == "test") & (df["mask_path"].notna()) & (df["mask_path"] != "")].reset_index(drop=True)
    
    if test_df.empty:
        print("No test set images with ground-truth masks found!")
        return

    img_size = tuple(cfg["img_size"])
    transform = get_transforms(img_size)

    # Output folder for visualization
    output_dir = Path("outputs/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 3. Predict and plot
    num_to_show = min(args.num_images, len(test_df))
    for idx in range(num_to_show):
        row = test_df.iloc[idx]
        
        # Read raw image and ground-truth mask
        orig_bgr = cv2.imread(row["image_path"])
        orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
        
        gt_mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.resize(gt_mask, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        gt_mask = (gt_mask > 0).astype(np.uint8)

        # Apply augmentations for model forward pass
        augmented = transform(image=orig_rgb)
        input_tensor = augmented["image"].unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            pred_mask_resized = torch.sigmoid(output).squeeze().cpu().numpy()
            pred_mask_binary = (pred_mask_resized > 0.5).astype(np.uint8)
            
            # Resize binary prediction back to match original image resolution
            pred_mask_final = cv2.resize(pred_mask_binary, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Plotting
        plt.figure(figsize=(15, 5))
        
        # Original Image
        plt.subplot(1, 3, 1)
        plt.title("Original Image")
        plt.imshow(orig_rgb)
        plt.axis("off")
        
        # Ground Truth Mask overlay
        plt.subplot(1, 3, 2)
        plt.title("Ground Truth Mask")
        plt.imshow(orig_rgb)
        plt.imshow(gt_mask, cmap="jet", alpha=0.4)
        plt.axis("off")
        
        # Predicted Mask overlay
        plt.subplot(1, 3, 3)
        plt.title("U-Net Predicted Mask")
        plt.imshow(orig_rgb)
        plt.imshow(pred_mask_final, cmap="jet", alpha=0.4)
        plt.axis("off")
        
        # Save output
        plt.tight_layout()
        save_path = output_dir / f"test_prediction_{idx}.png"
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"Saved visual prediction comparison to: {save_path}")


if __name__ == "__main__":
    main()
