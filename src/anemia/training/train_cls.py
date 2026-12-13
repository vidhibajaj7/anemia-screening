import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

from anemia.preprocessing.color import extract_handcrafted_color_features
from anemia.evaluation.metrics import (
    select_screening_threshold,
    compute_classification_metrics,
)


def build_feature_table(df: pd.DataFrame, normalize_color: bool = True) -> pd.DataFrame:
    """
    Reads image paths, applies color constancy, extracts 
    18 physiological color features, and returns a unified tabular dataframe.
    """
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting color features"):
        bgr = cv2.imread(row["image_path"])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        mask = None
        if isinstance(row.get("mask_path"), str) and len(row["mask_path"]) > 0:
            m = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
            if m is not None:
                # Resize mask to exactly match raw image dimensions (width, height)
                mask = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)



        feats = extract_handcrafted_color_features(rgb, mask=mask, normalize_color=normalize_color)
        feats["anemic"] = int(row["anemic"])
        feats["hb_gdL"] = float(row["hb_gdL"])
        feats["split"] = row["split"]
        feats["dataset"] = row["dataset"]
        rows.append(feats)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/classifier_baseline.yaml")
    parser.add_argument("--dataset", type=str, default="all", help="cp_anemic, eyes_defy_anemia, or all")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    master_csv_path = Path(cfg["paths"]["master_csv"])
    if not master_csv_path.exists():
        print(f"Error: Master CSV not found at {master_csv_path}. Please place datasets and run splits first.")
        return

    master_df = pd.read_csv(master_csv_path)
    if args.dataset != "all":
        master_df = master_df[master_df["dataset"] == args.dataset]

    feat_df = build_feature_table(master_df, normalize_color=True)
    if feat_df.empty:
        print("No features could be extracted. Please check image paths and file permissions.")
        return

    feature_cols = [
        c for c in feat_df.columns if c not in {"anemic", "hb_gdL", "split", "dataset"}
    ]

    train_df = feat_df[feat_df["split"] == "train"]
    val_df = feat_df[feat_df["split"] == "val"]
    test_df = feat_df[feat_df["split"] == "test"]

    X_train, y_train_cls, y_train_hb = train_df[feature_cols], train_df["anemic"].values, train_df["hb_gdL"].values
    X_val, y_val_cls, y_val_hb = val_df[feature_cols], val_df["anemic"].values, val_df["hb_gdL"].values
    X_test, y_test_cls, y_test_hb = test_df[feature_cols], test_df["anemic"].values, test_df["hb_gdL"].values

    # 1. Classification Pipeline
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=cfg["baseline_model"]["n_estimators"],
            max_depth=cfg["baseline_model"]["max_depth"],
            class_weight=cfg["baseline_model"]["class_weight"],
            random_state=cfg["seed"],
        )),
    ])
    clf.fit(X_train, y_train_cls)

    val_probs = clf.predict_proba(X_val)[:, 1]
    opt_thresh = select_screening_threshold(y_val_cls, val_probs, target_sensitivity=0.85)

    test_probs = clf.predict_proba(X_test)[:, 1]
    test_metrics = compute_classification_metrics(y_test_cls, test_probs, threshold=opt_thresh)

    # 2. Hb Regression Pipeline
    reg = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(
            n_estimators=cfg["baseline_model"]["n_estimators"],
            max_depth=cfg["baseline_model"]["max_depth"],
            random_state=cfg["seed"],
        )),
    ])
    reg.fit(X_train, y_train_hb)
    test_hb_preds = reg.predict(X_test)
    test_metrics["hb_mae_gdL"] = float(mean_absolute_error(y_test_hb, test_hb_preds))

    # Save results
    out_dir = Path(cfg["paths"]["outputs_dir"]) / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"baseline_results_{args.dataset}.json"
    with open(out_file, "w") as f:
        json.dump(test_metrics, f, indent=2)

    print("\n=== Baseline Test Results (Threshold Tuned on Val) ===")
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
