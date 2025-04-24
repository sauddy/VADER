from nn_utils.customer_loader import CustomImageDataset
from python_utils.path import DATA_PATH, LABEL_PATH, PROCESSED_DATA
import numpy as np

def test_split_reproducibility(num_runs=3):
    all_splits = []

    for _ in range(num_runs):
        dataset = CustomImageDataset(
            base_dir=DATA_PATH,
            csv_file=LABEL_PATH,
            split="train",
            transform=None,
        )
        all_splits.append(dataset.images)  # Assuming this is a NumPy array

    base_split = all_splits[0]
    for i, split in enumerate(all_splits[1:], start=1):
        if not np.array_equal(base_split, split):
            print(f"❌ Split mismatch at run {i}")
            return False

    print("✅ All splits are reproducible across runs.")
    return True

