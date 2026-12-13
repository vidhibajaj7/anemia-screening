import argparse
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm

from anemia.data.splits import (
    compute_phash,
    find_near_duplicates,
    create_patient_level_splits,
    verify_no_patient_leakage,
)


def is_valid_image(path: Path) -> bool:
    """Safely verifies that PIL can open and decode the image file."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


def parse_eyes_defy_anemia(raw_dir: Path, hb_threshold: float) -> pd.DataFrame:
    """Scans Eyes-Defy-Anemia directory (Italy & India cohorts) and builds unified rows."""
    records = []
    for cohort in ["Italy", "India"]:
        cohort_dir = raw_dir / cohort
        if not cohort_dir.exists():
            continue

        meta_files = list(cohort_dir.glob("*.xlsx")) + list(cohort_dir.glob("*.csv"))
        if not meta_files:
            continue

        meta_path = meta_files[0]
        meta_df = (
            pd.read_excel(meta_path)
            if meta_path.suffix == ".xlsx"
            else pd.read_csv(meta_path)
        )
        meta_df.columns = [str(c).strip().lower() for c in meta_df.columns]

        for _, row in meta_df.iterrows():
            pt_num = str(row.get("number", row.get("id", ""))).strip()
            if not pt_num or pt_num == "nan":
                continue
            if "." in pt_num:
                pt_num = pt_num.split(".")[0]

            # Fetch hemoglobin across 'hb', 'hgb', or 'hemoglobin' column names
            hb_val = row.get("hb", row.get("hgb", row.get("hemoglobin", np.nan)))
            if pd.isna(hb_val):
                continue

            # Convert European comma decimals (e.g., '15,1' -> '15.1')
            if isinstance(hb_val, str):
                hb_val = hb_val.replace(",", ".").strip()

            try:
                hb = float(hb_val)
            except ValueError:
                continue

            pt_folder = cohort_dir / pt_num
            if not pt_folder.exists():
                continue

            # Exclude segmentation masks (including dataset spelling typos like 'palplebral')
            mask_keywords = ("mask", "palpebral", "palplebral", "forniceal", "fornical")
            imgs = [
                p for p in pt_folder.glob("*.*")
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                and not any(k in p.name.lower() for k in mask_keywords)
                and is_valid_image(p)
            ]

            # Find palpebral mask (handling both spellings and verifying readability)
            masks = [
                p for p in pt_folder.glob("*.png")
                if ("palpebral" in p.name.lower() or "palplebral" in p.name.lower())
                and is_valid_image(p)
            ]
            mask_path = str(masks[0]) if masks else ""

            for img_path in imgs:
                records.append({
                    "image_path": str(img_path),
                    "mask_path": mask_path,
                    "dataset": "eyes_defy_anemia",
                    "cohort": cohort.lower(),
                    "patient_id": f"EDA_{cohort}_{pt_num}",
                    "hb_gdL": hb,
                    "anemic": int(hb < hb_threshold),
                    "age_group": "adult",
                })
    return pd.DataFrame(records)


def parse_cp_anemic(raw_dir: Path, hb_threshold: float) -> pd.DataFrame:
    """Scans CP-AnemiC directory and builds unified rows."""
    records = []
    meta_files = list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.xlsx"))
    if not meta_files:
        return pd.DataFrame(records)

    meta_path = meta_files[0]
    meta_df = (
        pd.read_excel(meta_path)
        if meta_path.suffix == ".xlsx"
        else pd.read_csv(meta_path)
    )
    meta_df.columns = [str(c).strip().lower() for c in meta_df.columns]

    for idx, row in meta_df.iterrows():
        img_name = str(row.get("image_id", row.get("filename", ""))).strip()
        if not img_name or img_name == "nan":
            continue

        hb_val = row.get("hb", row.get("hgb", row.get("hb_level", row.get("hemoglobin", np.nan))))
        if pd.isna(hb_val):
            continue

        if isinstance(hb_val, str):
            hb_val = hb_val.replace(",", ".").strip()

        try:
            hb = float(hb_val)
        except ValueError:
            continue

        candidates = [
            p for p in raw_dir.rglob(f"*{img_name}*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and is_valid_image(p)
        ]
        if not candidates:
            continue

        pt_id = str(row.get("patient_id", f"CPA_{idx}"))
        records.append({
            "image_path": str(candidates[0]),
            "mask_path": "",  # Pre-cropped
            "dataset": "cp_anemic",
            "cohort": "ghana_pediatric",
            "patient_id": f"CPA_{pt_id}",
            "hb_gdL": hb,
            "anemic": int(hb < hb_threshold),
            "age_group": "pediatric",
        })
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/classifier_baseline.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    hb_thresh = cfg["anemia_hb_threshold"]
    eda_df = parse_eyes_defy_anemia(Path(cfg["paths"]["raw_eyes_defy"]), hb_thresh)
    cpa_df = parse_cp_anemic(Path(cfg["paths"]["raw_cp_anemic"]), hb_thresh)

    master_df = pd.concat([eda_df, cpa_df], ignore_index=True)
    if master_df.empty:
        print("No raw images found yet. Place your downloaded datasets in 'data/raw/'.")
        return

    print(f"Loaded {len(master_df)} valid raw images.")

    tqdm.pandas(desc="Computing pHash")
    master_df["phash"] = master_df["image_path"].progress_apply(compute_phash)
    dups = find_near_duplicates(master_df, threshold=cfg["splitting"]["phash_threshold"])
    print(f"Found {len(dups)} near-duplicate pairs.")

    for idx1, idx2, _ in dups:
        shared_pt = master_df.loc[idx1, "patient_id"]
        master_df.loc[idx2, "patient_id"] = shared_pt

    split_dfs = []
    Path(cfg["paths"]["splits_dir"]).mkdir(parents=True, exist_ok=True)

    for ds_name, group in master_df.groupby("dataset"):
        split_g = create_patient_level_splits(
            group,
            patient_col="patient_id",
            target_col="anemic",
            val_size=cfg["splitting"]["val_size"],
            test_size=cfg["splitting"]["test_size"],
            seed=cfg["seed"],
        )
        verify_no_patient_leakage(split_g, patient_col="patient_id")
        split_dfs.append(split_g)

        out_path = Path(cfg["paths"]["splits_dir"]) / f"{ds_name}_splits.csv"
        split_g.to_csv(out_path, index=False)
        print(f"Saved leak-free splits for {ds_name} -> {out_path}")

    final_df = pd.concat(split_dfs, ignore_index=True)
    final_df.to_csv(cfg["paths"]["master_csv"], index=False)
    print(f"Saved master split map to -> {cfg['paths']['master_csv']}")


if __name__ == "__main__":
    main()
