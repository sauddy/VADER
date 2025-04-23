from python_utils.path import DATA_PATH, LABEL_PATH, PROCESSED_DATA
from nn_utils.customer_loader import CustomImageDataset
from nn_utils.image_transform import TransformPipeline
import torch
from torch.utils.data import DataLoader


def get_the_dataloaders(args):
    # Create the dataset
    transform = TransformPipeline()
    train_dataset = CustomImageDataset(
        base_dir=DATA_PATH,
        csv_file=LABEL_PATH,
        split="train",
        transform=transform,
        seed=args.fixed_seed,
        # npz_path=getattr(args, "train_npz", None), # Use cached path
    )
    val_dataset = CustomImageDataset(
        base_dir=DATA_PATH,
        csv_file=LABEL_PATH,
        split="val",
        transform=transform,
        seed=args.fixed_seed,
        # npz_path=getattr(args, "val_npz", None),
    )
    test_dataset = CustomImageDataset(
        base_dir=DATA_PATH,
        csv_file=LABEL_PATH,
        split="test",
        transform=transform,
        seed=args.fixed_seed,
        # npz_path=getattr(args, "test_npz", None),
    )

    # ====== Create DataLoader instances ================
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,  # , config.get("batch_size", 32),
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,  # config.get("batch_size", 32),
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,  # config.get("batch_size", 32),
        shuffle=False,
        num_workers=0,
    )

    return train_loader, val_loader, test_loader
