from nn_utils.customer_loader import CustomImageDataset
from python_utils.path import DATA_PATH, LABEL_PATH


def test_split_reproducibility(args, num_runs=3):
    all_splits = []

    for _ in range(num_runs):
        dataset = CustomImageDataset(
            base_dir=DATA_PATH,
            csv_file=LABEL_PATH,
            split="train",
            transform=None,
        )
        all_splits.append(dataset.images)  # Only checking image paths for simplicity
    # print(f"Let check the first 5 image paths {all_splits[1][:5]}")
    # Compare all splits with the first one
    base_split = all_splits[0]
    for i, split in enumerate(all_splits[1:], start=1):
        if base_split != split:
            print(f"❌ Split mismatch at run {i}")
            return False

    print("✅ All splits are reproducible across runs.")
    return True
