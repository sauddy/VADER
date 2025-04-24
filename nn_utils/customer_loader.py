from pathlib import Path
import random
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
import os
from python_utils.path import PROCESSED_DATA


class CustomImageDataset(Dataset):
    def __init__(
        self,
        base_dir,
        csv_file,
        split="train",
        transform=None,
        seed=42,
        verbose=True,  # Print the cached data
        max_index=700,
        num_images_per_folder=30,
    ):
        self.base_dir = Path(base_dir)
        self.csv_file = csv_file
        self.split = split
        self.transform = transform
        self.seed = seed
        self.max_index = max_index
        self.num_images_per_folder = num_images_per_folder
        self.verbose = verbose

        # Define default path
        self.npz_path = PROCESSED_DATA / f"cached_{split}_split.npz"

        if self.npz_path.exists():
            # if self.verbose:
            # print(f"Loading cached split from {self.npz_path}")
            data = np.load(self.npz_path, allow_pickle=True)
            self.images = data["images"]
            self.labels = data["labels"]
        else:
            print(f"No cached split found for {split}. Generating new split...")
            random.seed(self.seed)
            np.random.seed(self.seed)

            self.images, self.labels = self._load_images_and_labels()
            self._create_split()

            np.savez_compressed(self.npz_path, images=self.images, labels=self.labels)
            print(f"Saved split to {self.npz_path}")

    def _load_images_and_labels(self):
        images = []
        labels = []
        labels_df = pd.read_csv(self.csv_file)

        for _, row in tqdm(
            labels_df.iterrows(), total=len(labels_df), desc="Loading data"
        ):
            index = int(row["Index"] + 1)
            if index > self.max_index:
                continue

            label = row.values[1:].astype(float)
            subfolder = self.base_dir / f"RT_A_{index}"
            if not subfolder.exists():
                print(f"Subfolder {subfolder} does not exist, skipping.")
                continue

            # Get list of image files
            image_files = (
                list(subfolder.glob("*.png"))
                + list(subfolder.glob("*.jpg"))
                + list(subfolder.glob("*.jpeg"))
            )

            # Sample images
            num_to_sample = min(len(image_files), self.num_images_per_folder)
            selected = random.sample(image_files, num_to_sample)
            images.extend(selected)
            labels.extend([label] * len(selected))

        return images, labels

    def _create_split(self, train_ratio=0.8, val_ratio=0.1):
        combined = list(zip(self.images, self.labels))
        random.seed(self.seed)  # Ensure split reproducibility
        random.shuffle(combined)

        self.images, self.labels = zip(*combined)
        total = len(self.images)
        train_end = int(train_ratio * total)
        val_end = int((train_ratio + val_ratio) * total)

        if self.split == "train":
            self.images = self.images[:train_end]
            self.labels = self.labels[:train_end]
        elif self.split == "val":
            self.images = self.images[train_end:val_end]
            self.labels = self.labels[train_end:val_end]
        elif self.split == "test":
            self.images = self.images[val_end:]
            self.labels = self.labels[val_end:]
        else:
            raise ValueError(f"Invalid split '{self.split}'")

        print(f"Created {self.split} split with {len(self.images)} samples.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)
        return image, label
