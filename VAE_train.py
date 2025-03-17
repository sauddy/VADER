import os

import numpy as np
import torch
from nn_utils.customer_loader import CustomImageDataset
from nn_utils.image_transform import TransformPipeline
from nn_utils.loss import loss_function
from nn_utils.network import ImprovedVAE
from python_utils.constant import get_device
from python_utils.path import DATA_PATH, LABEL_PATH, SAVED_MODEL_PATH
from python_utils.visual import make_grid, show
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def train_vae(
    model,
    train_loader,
    test_loader,
    optimizer,
    epochs,
    device,
    checkpoint_dir="checkpoints",
    save_every=5,
):
    start_epoch = 0

    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Check if a checkpoint exists
    latest_checkpoint = None
    checkpoint_files = sorted(
        [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
    )
    if checkpoint_files:
        latest_checkpoint = checkpoint_files[-1]
        checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
        print(f"Checkpoint found at '{checkpoint_path}', loading model...")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Model loaded. Resuming training from epoch {start_epoch}...")

    model.train()
    latent_means = []
    latent_logvars = []
    labels_list = []

    for epoch in range(start_epoch, epochs):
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

        # Save model checkpoint after every 'save_every' epochs
        if (epoch + 1) % save_every == 0:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            checkpoint_path = os.path.join(
                checkpoint_dir, f"vae_model_epoch_{epoch + 1}.pth"
            )
            torch.save(checkpoint, checkpoint_path)
            print(f"Checkpoint saved at '{checkpoint_path}' after epoch {epoch + 1}")

    print("Training completed. Final model saved successfully!")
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
    torch.save(model.encoder.state_dict(), SAVED_MODEL_PATH / "vae_encoder.pth")
    torch.save(model.decoder.state_dict(), SAVED_MODEL_PATH / "vae_decoder.pth")
    print("Encoder and Decoder parts saved separately!")

    return latent_means, latent_logvars, labels_list


if __name__ == "__main__":

    target_directory = DATA_PATH
    # Specify the path to your folder and CSV file
    path = target_directory  # Adjust this path to your dataset folder
    csv_file = LABEL_PATH

    # Create the dataset
    transform = TransformPipeline()
    dataset = CustomImageDataset(base_dir=path, csv_file=csv_file, transform=transform)

    # Split dataset into train and test sets
    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size]
    )

    # Hyperparameters:
    learning_rate = 1e-3
    epochs = 150
    batch_size = 32  # Adjust based on your GPU/CPU memory
    saving_checkpoint_int = 10
    # Create DataLoader instances
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )  # Set num_workers to 0
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )  # Set num_workers to 0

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
latent_means, latent_logvars, labels = train_vae(
    model,
    train_loader,
    test_loader,
    optimizer,
    epochs,
    device,
    checkpoint_dir=SAVED_MODEL_PATH / "checkpoints",
    save_every=saving_checkpoint_int,
)

# Folder to save the VAE outputs for later use
VAE_OUTPUTS = SAVED_MODEL_PATH / "VAE_outputs/"
VAE_OUTPUTS.mkdir(parents=True, exist_ok=True)

# Saving latent means and variances to disk
np.save(VAE_OUTPUTS / "latent_means.npy", latent_means)
np.save(VAE_OUTPUTS / "latent_logvars.npy", latent_logvars)
np.save(VAE_OUTPUTS / "labels.npy", labels)
