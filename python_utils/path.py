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
# Default local data path
local_data_path = Path(__file__).parent.parent.parent / "image_directory_complete"

# Remote data path (exceptional case)
remote_data_path = (
    Path(__file__).parent.parent.parent.parent
    / "DPNNet-RT-20Mar223"
    / "image_directory_complete"
)

# Check if the default local path exists; if not, fall back to the remote path
if local_data_path.exists():
    DATA_PATH = local_data_path
elif remote_data_path.exists():
    DATA_PATH = remote_data_path
else:
    raise FileNotFoundError(
        f"Data path not found. Checked both local ({local_data_path}) and remote ({remote_data_path}) paths."
    )

# Path to the label file
LABEL_PATH = Path(__file__).parent.parent.parent / "Exoplanet_disk.csv"

# Path to save the trained VAE model
SAVED_MODEL_PATH = SAVING_DIR / "VAE_Trained_Model"
SAVED_MODEL_PATH.mkdir(parents=True, exist_ok=True)
