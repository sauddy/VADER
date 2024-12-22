"""
Setup the canonical paths used by this project
"""

from pathlib import Path

# Define paths
SAVING_DIR = Path(__file__).parent.parent / "result_folder"
SAVING_DIR.mkdir(parents=True, exist_ok=True)

# FOLDER To save the split data
PROCESSED_DATA = SAVING_DIR / "Processed_data"
PROCESSED_DATA.mkdir(parents=True, exist_ok=True)

# Path to the data
DATA_PATH = Path(__file__).parent.parent.parent / "image_directory_complete"
LABEL_PATH = Path(__file__).parent.parent.parent / "Exoplanet_disk.csv"

# Path to save the trained VAE model
SAVED_MODEL_PATH = SAVING_DIR / "VAE_Trained_Model"
SAVED_MODEL_PATH.mkdir(parents=True, exist_ok=True)
