import os
import shutil
from pathlib import Path
import kagglehub

def download_dataset_locally(dataset_handle: str, target_dir_name: str):
    """
    Downloads a dataset via kagglehub and copies it 
    directly into your local project's data/raw directory.
    """
    # Define project directories
    project_root = Path(__file__).resolve().parent.parent
    local_raw_dir = project_root / "data" / "raw" / target_dir_name
    
    print(f"\n--- Downloading {dataset_handle} via kagglehub ---")
    # Download using kagglehub (returns global cache path)
    cache_path = Path(kagglehub.dataset_download(dataset_handle))
    print(f"Downloaded temporarily to: {cache_path}")
    
    # Ensure local raw directory exists
    local_raw_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy files from global cache to your local raw directory
    print(f"Copying files to: {local_raw_dir}")
    for item in cache_path.iterdir():
        dest = local_raw_dir / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
            
    print(f"✓ Success! Dataset is now ready locally in: {local_raw_dir}")

if __name__ == "__main__":
    # Download and set up Eyes-Defy-Anemia locally
    download_dataset_locally(
        dataset_handle="harshwardhanfartale/eyes-defy-anemia", 
        target_dir_name="eyes_defy_anemia"
    )
