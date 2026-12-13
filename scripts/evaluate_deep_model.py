import argparse
import json
from pathlib import Path
import yaml
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix

from anemia.models.classifier import MultiTaskResNet
from anemia.training.train_deep_cls import EyelidCropDataset, get_transforms


def run_inference(model, loader, device):
    model.eval()
    all_probs, all_targets_clf = [], []
    all_preds_reg, all_targets_reg = [], []

    with torch.no_grad():
        for images, targets_clf, targets_reg in loader:
            images = images.to(device)
            logits, reg_out = model(images)

            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            preds_hb = reg_out.squeeze(-1).cpu().numpy()

            all_probs.extend(np.atleast_1d(probs).tolist())
            all_targets_clf.extend(np.atleast_1d(targets_clf.squeeze(-1).numpy()).tolist())
            all_preds_reg.extend(np.atleast_1d(preds_hb).tolist())
            all_targets_reg.extend(np.atleast_1d(targets_reg.squeeze(-1).numpy()).tolist())

    return (
        np.array(all_targets_clf, dtype=int),
        np.array(all_probs, dtype=float),
        np.array(all_targets_reg, dtype=float),
        np.array(all_preds_reg, dtype=float),
    )


def find_sensitivity_threshold(y_true, y_prob, target_sensitivity=0.85):
    """Finds the decision threshold that yields at least the target sensitivity."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # Filter thresholds that satisfy target sensitivity
    valid_indices = np.where(recalls >= target_sensitivity)[0]
    if len(valid_indices) == 0:
        return 0.5
    # Get the index of the highest precision among those that satisfy the sensitivity
    best_idx = valid_indices[np.argmax(precisions[valid_indices])]
    if best_idx < len(thresholds):
        return thresholds[best_idx]
    return 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/resnet_baseline.yaml")
    parser.add_argument("--target_sensitivity", type=float, default=0.85)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = pd.read_csv(cfg["paths"]["master_csv"])
    img_size = tuple(cfg["img_size"])
    eval_tf = get_transforms(img_size, is_train=False)

    val_ds = EyelidCropDataset(df[df["split"] == "val"], img_size, eval_tf)
    test_ds = EyelidCropDataset(df[df["split"] == "test"], img_size, eval_tf)

    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

    ckpt_path = Path(cfg["paths"]["checkpoints_dir"]) / "best_deep_model.pth"
    if not ckpt_path.exists():
        print(f"Checkpoint not found at {ckpt_path}. Run train_deep_cls.py first!")
        return

    model = MultiTaskResNet(cfg["model"]["backbone_name"], pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"Loaded checkpoint -> {ckpt_path}")

    # Tune threshold on Validation set
    y_val, prob_val, _, _ = run_inference(model, val_loader, device)
    opt_thresh = find_sensitivity_threshold(y_val, prob_val, target_sensitivity=args.target_sensitivity)

    # Evaluate on unseen Test set
    y_test, prob_test, hb_true, hb_pred = run_inference(model, test_loader, device)
    
    # Calculate classification metrics
    auroc = roc_auc_score(y_test, prob_test)
    preds_binary = (prob_test >= opt_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_binary).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    # Calculate regression metrics
    mae = np.mean(np.abs(hb_true - hb_pred))

    results = {
        "model": "MultiTaskResNet18",
        "val_tuned_threshold": float(opt_thresh),
        "auroc": float(auroc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "ppv_precision": float(ppv),
        "npv": float(npv),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "hb_mae_gdL": float(mae),
    }

    print("\n=== Deep Multi-Task ResNet Test Results ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
