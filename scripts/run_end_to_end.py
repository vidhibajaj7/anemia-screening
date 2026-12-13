import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import yaml
from albumentations import Compose, Resize, Normalize
from albumentations.pytorch import ToTensorV2

from anemia.preprocessing.quality import check_image_quality
from anemia.models.segmenter import EyelidSegmenter
from anemia.models.classifier import MultiTaskResNet


def get_preprocess(img_size: tuple):
    return Compose([
        Resize(img_size[0], img_size[1]),
        Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])


def compute_gradcam(model: MultiTaskResNet, input_tensor: torch.Tensor) -> np.ndarray:
    """Computes a Grad-CAM heatmap from the final convolutional layer of ResNet18."""
    activations = []
    gradients = []

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.backbone.layer4[-1]
    h_f = target_layer.register_forward_hook(forward_hook)
    h_b = target_layer.register_full_backward_hook(backward_hook)

    model.zero_grad()
    logits, _ = model(input_tensor)
    score = logits[0, 0]
    score.backward()

    h_f.remove()
    h_b.remove()

    grads = gradients[0].detach().cpu().numpy()[0]      # (C, H, W)
    fmaps = activations[0].detach().cpu().numpy()[0]    # (C, H, W)
    weights = np.mean(grads, axis=(1, 2))               # (C,)

    cam = np.zeros(fmaps.shape[1:], dtype=np.float32)
    for w, fmap in zip(weights, fmaps):
        cam += w * fmap

    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default="", help="Path to a raw eye image (optional)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pick a sample test image automatically if none provided
    if not args.image:
        df = pd.read_csv("data/splits/master_metadata.csv")
        test_row = df[df["split"] == "test"].iloc[0]
        img_path = test_row["image_path"]
        true_hb = test_row["hb_gdL"]
    else:
        img_path = args.image
        true_hb = None

    bgr = cv2.imread(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 1. Quality Gate (Using dot attribute access)
    qc = check_image_quality(rgb)
    print(f"Quality Check -> Passed: {qc.passed} | Metrics: {qc}")

    # 2. Automated U-Net Segmentation
    seg_model = EyelidSegmenter("resnet18", encoder_weights=None).to(device)
    seg_model.load_state_dict(torch.load("outputs/checkpoints/best_unet.pth", map_location=device))
    seg_model.eval()

    seg_tf = get_preprocess((256, 256))
    seg_in = seg_tf(image=rgb)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        pred_mask_small = (torch.sigmoid(seg_model(seg_in)).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
    pred_mask = cv2.resize(pred_mask_small, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    # Crop ROI using U-Net predicted mask
    y_idx, x_idx = np.where(pred_mask > 0)
    if len(y_idx) > 0 and len(x_idx) > 0:
        ymin, ymax, xmin, xmax = y_idx.min(), y_idx.max(), x_idx.min(), x_idx.max()
        roi_rgb = rgb[ymin:ymax, xmin:xmax]
    else:
        roi_rgb = rgb

    # 3. Multi-Task Classification, Hb Regression & Grad-CAM
    cls_model = MultiTaskResNet("resnet18", pretrained=False).to(device)
    cls_model.load_state_dict(torch.load("outputs/checkpoints/best_deep_model.pth", map_location=device))
    cls_model.eval()

    cls_tf = get_preprocess((224, 224))
    cls_in = cls_tf(image=roi_rgb)["image"].unsqueeze(0).to(device)
    cls_in.requires_grad_(True)

    logits, reg_hb = cls_model(cls_in)
    anemia_prob = float(torch.sigmoid(logits).item())
    pred_hb = float(reg_hb.item())
    cam = compute_gradcam(cls_model, cls_in)
    cam_resized = cv2.resize(cam, (roi_rgb.shape[1], roi_rgb.shape[0]))

    # 4. Save Full Visual Report (Using dot attribute access)
    out_dir = Path("outputs/visualizations")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "end_to_end_pipeline.png"

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.title(f"1. Raw Input (QC Passed: {qc.passed})")
    plt.imshow(rgb)
    plt.imshow(pred_mask, cmap="jet", alpha=0.35)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("2. Auto-Segmented Eyelid ROI")
    plt.imshow(roi_rgb)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    hb_str = f"Pred Hb: {pred_hb:.1f} g/dL" + (f" (True: {true_hb:.1f})" if true_hb is not None else "")
    plt.title(f"3. Grad-CAM | {hb_str}\nAnemia Risk: {anemia_prob*100:.1f}%")
    plt.imshow(roi_rgb)
    plt.imshow(cam_resized, cmap="jet", alpha=0.45)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved End-to-End Grad-CAM visualization to -> {save_path}")


if __name__ == "__main__":
    main()
