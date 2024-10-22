import os
import re
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import numpy as np

from nn_utils.network import ImprovedVAE
from nn_utils.customer_loader import CustomImageDataset


def extract_number(folder_name):
    # Extracts the number at the end of the folder name
    match = re.search(r'_(\d+)$', folder_name)
    return int(match.group(1)) if match else None

def organize_folders(source_dir, target_dir):
    # Create the target directory if it doesn't exist
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)

    # Get all folders in the source directory
    folders = [f for f in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, f))]

    # Sort the folders based on the extracted number
    sorted_folders = sorted(folders, key=extract_number)

    # Move each folder to the target directory in sorted order
    for folder in sorted_folders:
        source_path = os.path.join(source_dir, folder)
        target_path = os.path.join(target_dir, folder)
        shutil.move(source_path, target_path)
        print(f'Moved: {folder}')

if __name__ == '__main__':
    source_directory = '/Users/sayantanauddy/Documents/Projects/Dpnnet_VAE/image_directory_complete'  # Replace with your source directory path
    target_directory = '/Users/sayantanauddy/Documents/Projects/Dpnnet_VAE/image_directory_complete'  # Replace with your target directory path

    organize_folders(source_directory, target_directory)

class CustomCrop:
    def __init__(self, left, top, right, bottom):
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom

    def __call__(self, img):
        img = img.crop((self.left, self.top, self.right, self.bottom))
        return img

# Define the transformation pipeline
class TransformPipeline:
    def __init__(self):
        self.transforms = [
            CustomCrop(left=120, top=70, right=470, bottom=400),
            self.resize,
            self.convert_to_rgb,
            self.normalize,
            self.to_tensor
        ]

    def __call__(self, img):
        for transform in self.transforms:
            img = transform(img)
        return img

    @staticmethod
    def resize(img):
        return img.resize((256, 256))

    @staticmethod
    def convert_to_rgb(img):
        return img.convert('RGB')

    @staticmethod
    def normalize(img):
        return (np.array(img, dtype=np.float32) / 255.0)

    @staticmethod
    def to_tensor(img):
        return torch.tensor(img).permute(2, 0, 1)  # Change to CxHxW format


# Custom function to create a grid of images
def make_grid(images, nrow=8, padding=2):
    c, h, w = images[0].shape
    grid = np.zeros((c, h * ((len(images) + nrow - 1) // nrow) + padding * ((len(images) + nrow - 1) // nrow - 1),
                     w * nrow + padding * (nrow - 1)))
    for i, img in enumerate(images):
        row = i // nrow
        col = i % nrow
        grid[:, row * (h + padding):row * (h + padding) + h,
             col * (w + padding):col * (w + padding) + w] = img.numpy()
    return torch.tensor(grid)

# Visualization function
def show(img, labels):
    npimg = img.numpy()
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.imshow(np.transpose(npimg, (1, 2, 0)), interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for i, label in enumerate(labels):
        label_str = f'{label[3]:.6f}'
        ax.text((i % 8) * 256 + 32, (i // 8) * 256 + 32, f'{label_str}', color='red', ha='center', va='center', fontsize=12)
    plt.show()

if __name__ == "__main__":
    # Specify the path to your folder and CSV file
    path = target_directory  # Adjust this path to your dataset folder
    csv_file = '/Users/sayantanauddy/Documents/Projects/Dpnnet_VAE/Exoplanet_disk.csv'  # Adjust this path to your CSV file

    # Create the dataset
    transform = TransformPipeline()
    dataset = CustomImageDataset(base_dir=path, csv_file=csv_file, transform=transform)

    # Split dataset into train and test sets
    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    # Create DataLoader instances
    batch_size = 32  # Adjust based on your GPU/CPU memory
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)  # Set num_workers to 0
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)  # Set num_workers to 0
    # print("Data loader created")
    # # Check the first batch of images
    # dataiter = iter(train_loader)
    # images, labels = next(dataiter)

    # Visualize the first batch of images
    #show(make_grid(images), labels)



### Device Configuration
has_gpu = torch.cuda.is_available()
has_mps = torch.backends.mps.is_built()

device = (
        "mps"
        if torch.backends.mps.is_built()
        else "cuda:0" if torch.cuda.is_available() else "cpu"
    )

print(f"GPU Availability      : {'AVAILABLE' if has_gpu else 'NOT AVAILABLE'}")
print(f"MPS (Apple Metal)     : {'AVAILABLE' if has_mps else 'NOT AVAILABLE'}")
print(f"Target Device         : {device}")

# Initialize the model and send to device
model = ImprovedVAE(image_channels=3, latent_dim=32).to(device)


def loss_function(x, x_hat, mean, log_var):
    # Flatten the inputs and outputs to compare corresponding pixels
    x = x.view(-1, 3 * 256 * 256)  # Flatten input images to [batch_size, 3*256*256]
    x_hat = x_hat.view(-1, 3 * 256 * 256)  # Flatten reconstructed images to [batch_size, 3*256*256]

    # Reconstruction loss using Mean Squared Error
    reproduction_loss = F.mse_loss(x_hat, x, reduction='sum')

    # Kullback-Leibler divergence
    KLD = -0.5 * torch.sum(1 + log_var - mean.pow(2) - log_var.exp())

    return reproduction_loss + KLD


def train_vae(model, train_loader, test_loader, optimizer, epochs, device):
    model.train()
    latent_means = []
    latent_logvars = []
    labels_list = []

    for epoch in range(epochs):
        overall_loss = 0
        num_batches = 0
        print(f"Epoch = {epoch}")
        # Training loop
        for batch in train_loader:
            optimizer.zero_grad()
            x, labels = batch
            x = x.to(device)
            x_hat, mean, logvar = model(x)
            loss = loss_function(x, x_hat, mean, logvar)
            loss.backward()
            optimizer.step()

            overall_loss += loss.item()
            num_batches += 1

        average_loss = overall_loss / num_batches
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {average_loss:.6f}")
        #visualize_examples(x, x_hat, epoch)

        # Validation loop
        model.eval()
        with torch.no_grad():
            val_loss = 0
            val_batches = 0
            for batch in test_loader:
                x, labels = batch
                x = x.to(device)
                x_hat, mean, logvar = model(x)
                loss = loss_function(x, x_hat, mean, logvar)
                val_loss += loss.item()
                val_batches += 1
            val_loss /= val_batches
            print(f"Epoch {epoch + 1}/{epochs}, Validation Loss: {val_loss:.6f}")
        model.train()

        # Store latent means, logvars, and labels only during the last epoch
        if epoch == epochs - 1:
            for batch in train_loader:
                x, labels = batch
                x = x.to(device)
                with torch.no_grad():
                    mean, logvar = model.encode(x)
                latent_means.append(mean.cpu().numpy())
                latent_logvars.append(logvar.cpu().numpy())
                labels_list.append(labels.cpu().numpy())

    # Return the accumulated latent means, logvars, and labels for the last epoch
    latent_means = np.concatenate(latent_means, axis=0)
    latent_logvars = np.concatenate(latent_logvars, axis=0)
    labels_list = np.concatenate(labels_list, axis=0)

    torch.save(model.state_dict(), 'vae_model.pth')
    print("VAE model saved successfully!")

    # Save encoder and decoder separately
    torch.save(model.encoder.state_dict(), 'vae_encoder.pth')
    torch.save(model.decoder.state_dict(), 'vae_decoder.pth')
    print("Encoder and Decoder parts saved separately!")

    return latent_means, latent_logvars, labels_list

# Define device and model
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = ImprovedVAE(image_channels=3, latent_dim=32).to(device)

# Optimizer setup
optimizer = Adam(model.parameters(), lr=1e-3)
print("I am before the train function")
# Example call to the training function
# Assuming train_loader and test_loader are defined elsewhere
latent_means, latent_logvars, labels = train_vae(model, train_loader, test_loader, optimizer, epochs=150, device=device)

# Saving latent means and variances to disk
np.save('latent_means.npy', latent_means)
np.save('latent_logvars.npy', latent_logvars)
np.save('labels.npy', labels)