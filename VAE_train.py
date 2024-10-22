
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import torch
import torch.nn as nn

from torch.optim import Adam
import numpy as np

from nn_utils.network import ImprovedVAE
from nn_utils.customer_loader import CustomImageDataset
from nn_utils.image_transform import TransformPipeline 
from nn_utils.loss import loss_function
from python_utils.constant import get_device
from python_utils.visual import show, make_grid

def train_vae(model, train_loader, test_loader, optimizer, epochs, device):
    model.train()
    latent_means = []
    latent_logvars = []
    labels_list = []

    for epoch in range(epochs):
        overall_loss = 0
        num_batches = 0
        print(f"Epoch = {epoch + 1}/{epochs}")
        
        # Training loop with tqdm progress bar
        for batch in tqdm(train_loader, desc="Training", leave=False):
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
        #TODO: We want to monitor the val and train loss 
        # Validation loop
        model.eval()
        with torch.no_grad():
            val_loss = 0
            val_batches = 0
            for batch in tqdm(test_loader, desc="Validating", leave=False):
                x, labels = batch
                x = x.to(device)
                x_hat, mean, logvar = model(x)
                loss = loss_function(x, x_hat, mean, logvar)
                val_loss += loss.item()
                val_batches += 1
            val_loss /= val_batches
            print(f"Epoch {epoch + 1}/{epochs}, Validation Loss: {val_loss:.6f}")
        model.train()
    torch.save(model.state_dict(), 'vae_model.pth')
    print("VAE model saved successfully!")

    # Save encoder and decoder sep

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
    #TODO We need to add checkpoints for restarting the model runsarately
    torch.save(model.encoder.state_dict(), 'vae_encoder.pth')
    torch.save(model.decoder.state_dict(), 'vae_decoder.pth')
    print("Encoder and Decoder parts saved separately!")

    return latent_means, latent_logvars, labels_list




if __name__ == "__main__":

    target_directory = '/Users/sayantanauddy/Documents/Projects/Dpnnet_VAE/image_directory_complete'  # Replace with your target directory path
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


    #Hyperparameters:
    learning_rate = 1e-3
    epochs = 2 
    batch_size = 4  # Adjust based on your GPU/CPU memory

    # Create DataLoader instances
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)  # Set num_workers to 0
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)  # Set num_workers to 0
    
    # ## This part if for sanity check
    # # Check the first batch of images
    # dataiter = iter(train_loader)
    # images, labels = next(dataiter)
    # print(f"shape of the labels {labels.shape}")

    # # Visualize the first batch of images
    # show(make_grid(images), labels)



### Device Configuration
device = get_device()

# Initialize the model and send to device
model = ImprovedVAE(image_channels=3, latent_dim=32).to(device)

# Optimizer setup
optimizer = Adam(model.parameters(), lr=learning_rate)

# Assuming train_loader and test_loader are defined elsewhere
latent_means, latent_logvars, labels = train_vae(model, train_loader, test_loader, optimizer, epochs=epochs, device=device)

#TODO: Make a folder where can save the outputs from the runs
# Saving latent means and variances to disk
np.save('latent_means.npy', latent_means)
np.save('latent_logvars.npy', latent_logvars)
np.save('labels.npy', labels)