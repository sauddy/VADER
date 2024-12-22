import os
import random

import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

print("testing github")
print("2nd commit")
print("change made by sayantan")


# Custom dataset class
class CustomImageDataset(Dataset):
    def __init__(self, base_dir, csv_file, transform=None):
        self.base_dir = base_dir
        self.transform = transform
        self.labels_df = pd.read_csv(csv_file)
        self.images, self.labels = self._load_images_and_labels()

    def _load_images_and_labels(self):
        images = []
        labels = []
        subfolders = sorted([f.path for f in os.scandir(self.base_dir) if f.is_dir()])
        total_subfolders = len(subfolders)

        for idx, (_, row) in enumerate(
            tqdm(
                self.labels_df.iterrows(),
                total=len(self.labels_df),
                desc="Processing subfolders",
            )
        ):
            index = int(row["Index"])
            if index > 700:
                continue  # Skip subfolders with index greater than 700
            label = row.values[1:].astype(
                float
            )  # Assuming the label is in the columns after 'Index'
            subfolder_name = f"RT_A_{index}"
            subfolder_path = os.path.join(self.base_dir, subfolder_name)

            if not os.path.exists(subfolder_path):
                print(f"Subfolder {subfolder_path} does not exist, skipping.")
                continue

            # Get all image files in the subfolder
            image_files = [
                f
                for f in os.listdir(subfolder_path)
                if f.endswith((".png", ".jpg", ".jpeg"))
            ]

            # Randomly select 30 images from the subfolder (or fewer if less than 30 exist)
            selected_images = random.sample(image_files, min(len(image_files), 30))

            for image_file in selected_images:
                images.append(os.path.join(subfolder_path, image_file))
                labels.append(label)

        return images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")  # Ensure image is in RGB format

        if self.transform:
            image = self.transform(image)
        return image, label
