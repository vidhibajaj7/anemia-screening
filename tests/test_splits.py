import pandas as pd
from anemia.data.splits import create_patient_level_splits, verify_no_patient_leakage


def test_patient_level_splits_no_leakage():
    """Generates synthetic patient records and validates strict dataset splitting."""
    records = []
    for pt_idx in range(60):
        anemic_label = 1 if pt_idx % 2 == 0 else 0
        # Simulating multiple images per patient (1-3 images)
        for img_num in range((pt_idx % 3) + 1):
            records.append({
                "image_path": f"dummy_{pt_idx}_{img_num}.jpg",
                "patient_id": f"PT_{pt_idx:03d}",
                "anemic": anemic_label,
                "hb_gdL": 9.5 if anemic_label else 13.2,
            })

    df = pd.DataFrame(records)
    split_df = create_patient_level_splits(
        df, patient_col="patient_id", target_col="anemic", val_size=0.15, test_size=0.15, seed=42
    )

    assert "split" in split_df.columns
    assert set(split_df["split"].unique()) == {"train", "val", "test"}
    assert verify_no_patient_leakage(split_df, patient_col="patient_id") is True
