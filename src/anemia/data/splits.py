from pathlib import Path
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
from PIL import Image
import imagehash
from sklearn.model_selection import train_test_split


def compute_phash(image_path: str | Path) -> str:
    """Computes perceptual hash of an image to detect exact or near duplicates."""
    with Image.open(image_path) as img:
        return str(imagehash.phash(img))


def find_near_duplicates(
    df: pd.DataFrame, path_col: str = "image_path", threshold: int = 4
) -> List[Tuple[int, int, int]]:
    """
    Finds pairs of images whose perceptual hash Hamming distance is <= threshold.
    Returns list of tuples: (idx_1, idx_2, hamming_distance).
    """
    hashes = []
    for idx, row in df.iterrows():
        h = imagehash.hex_to_hash(row["phash"])
        hashes.append((idx, h))

    duplicates = []
    n = len(hashes)
    for i in range(n):
        for j in range(i + 1, n):
            dist = hashes[i][1] - hashes[j][1]
            if dist <= threshold:
                duplicates.append((hashes[i][0], hashes[j][0], dist))
    return duplicates


def create_patient_level_splits(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    target_col: str = "anemic",
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Splits a dataframe into train, val, and test sets such that:
    1. NO patient_id appears in more than one split (zero patient leakage).
    2. Class balance (target_col) is stratified across splits at the patient level.
    """
    df = df.copy()

    # Aggregate to patient level for stratification (majority or max label per patient)
    patient_df = (
        df.groupby(patient_col)[target_col]
        .agg(lambda s: int(s.mode().iloc[0]))
        .reset_index()
    )

    patients = patient_df[patient_col].values
    patient_labels = patient_df[target_col].values

    # First split: Train+Val vs Test
    train_val_pts, test_pts = train_test_split(
        patients,
        test_size=test_size,
        stratify=patient_labels,
        random_state=seed,
    )

    # Second split: Train vs Val
    train_val_df = patient_df[patient_df[patient_col].isin(train_val_pts)]
    relative_val_size = val_size / (1.0 - test_size)

    train_pts, val_pts = train_test_split(
        train_val_df[patient_col].values,
        test_size=relative_val_size,
        stratify=train_val_df[target_col].values,
        random_state=seed,
    )

    # Map back to image-level dataframe
    split_map: Dict[str, str] = {}
    for p in train_pts:
        split_map[p] = "train"
    for p in val_pts:
        split_map[p] = "val"
    for p in test_pts:
        split_map[p] = "test"

    df["split"] = df[patient_col].map(split_map)
    return df


def verify_no_patient_leakage(df: pd.DataFrame, patient_col: str = "patient_id") -> bool:
    """Asserts that train, val, and test sets have strictly disjoint patient IDs."""
    train_pts = set(df[df["split"] == "train"][patient_col])
    val_pts = set(df[df["split"] == "val"][patient_col])
    test_pts = set(df[df["split"] == "test"][patient_col])

    assert train_pts.isdisjoint(val_pts), f"Leakage between train & val: {train_pts & val_pts}"
    assert train_pts.isdisjoint(test_pts), f"Leakage between train & test: {train_pts & test_pts}"
    assert val_pts.isdisjoint(test_pts), f"Leakage between val & test: {val_pts & test_pts}"
    return True
