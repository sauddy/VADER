import argparse
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import psutil
import ray
import ray.data
import torch
import torch.nn as nn
from nn_utils.customer_loader import CustomImageDataset
from nn_utils.image_transform import TransformPipeline
from nn_utils.loss import loss_function

# from nn_utils.network import VAE_DPNNET, ImprovedVAE
from python_utils.path import DATA_PATH, LABEL_PATH, SAVED_MODEL_PATH

# from python_utils.constant import get_device
from python_utils.visual import make_grid, show
from ray import train, tune
from ray.train import Checkpoint
from ray.tune.schedulers.pb2 import PB2  # PopulationBasedTraining
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm


class VAE_DPNNET(nn.Module):
    def __init__(self, config):
        super(VAE_DPNNET, self).__init__()

        self.image_channels = 3
        self.latent_dim = config.get("latent_dim", 32)
        self.num_layers = config.get("num_layers", 3)

        # Encoder
        encoder_layers = []
        in_channels = self.image_channels
        for i in range(self.num_layers):
            out_channels = 64 * (2**i)
            encoder_layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
            )
            encoder_layers.append(nn.ReLU())
            in_channels = out_channels

        self.encoder = nn.Sequential(*encoder_layers)

        # Calculate flattened size based on image size and num_layers
        self.flattened_size = out_channels * (256 // (2**self.num_layers)) ** 2

        # Latent vectors mu and logvar
        self.fc_mu = nn.Linear(self.flattened_size, self.latent_dim)
        self.fc_var = nn.Linear(self.flattened_size, self.latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(self.latent_dim, self.flattened_size)

        decoder_layers = []
        in_channels = (
            out_channels  # Start with the output channels from the encoder's last layer
        )
        for i in range(self.num_layers - 1, -1, -1):
            out_channels = 64 * (2**i)
            decoder_layers.append(
                nn.ConvTranspose2d(
                    in_channels, out_channels, kernel_size=4, stride=2, padding=1
                )
            )
            decoder_layers.append(nn.ReLU())
            in_channels = out_channels

        decoder_layers.append(
            nn.ConvTranspose2d(
                in_channels, self.image_channels, kernel_size=4, stride=2, padding=1
            )
        )
        decoder_layers.append(nn.Sigmoid())

        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        x = self.encoder(x)
        x = torch.flatten(x, start_dim=1)
        mean = self.fc_mu(x)
        logvar = self.fc_var(x)
        return mean, logvar

    def reparameterization(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)
        return mean + epsilon * std

    def decode(self, z):
        z = self.decoder_input(z)
        # Reshape z to the correct size based on the encoder output dimensions
        H = W = 256 // (2**self.num_layers)  # Adjust based on the input size of 256
        z = z.view(-1, 64 * (2 ** (self.num_layers - 1)), H, W)
        return self.decoder(z)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = self.reparameterization(mean, logvar)
        x_hat = self.decode(z)
        return x_hat, mean, logvar


def train_vae(config):

    # Create the dataset
    transform = TransformPipeline()
    dataset = CustomImageDataset(
        base_dir=DATA_PATH, csv_file=LABEL_PATH, transform=transform
    )

    # Define sizes for train, validation, and test splits
    train_size = int(0.2 * len(dataset))  # 80% for training
    val_size = int(0.1 * len(dataset))  # 10% for validation
    test_size = len(dataset) - train_size - val_size  # remaining 10% for testing

    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    # Create DataLoader instances
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=False,
        num_workers=0,
    )

    # Initialize the model and send to device
    # model = ImprovedVAE(image_channels=3, latent_dim=32).to(device)
    model = VAE_DPNNET(config).to(device)

    # Optimizer setup
    optimizer = Adam(model.parameters(), config.get("learning_rate", 1e-5))

    train_losses = []
    val_losses = []
    # If `train.get_ch
    checkpoint = train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_dict = torch.load(os.path.join(checkpoint_dir, "checkpoint.pt"))

        # Load model and optimizer states
        model.load_state_dict(checkpoint_dict["model_state_dict"])
        optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])

        # Adjust optimizer parameters if specified in config
        for param_group in optimizer.param_groups:
            if "learning_rate" in config:
                param_group["learning_rate"] = config["learning_rate"]
            if "weight_decay" in optimizer.param_groups:
                param_group["weight_decay"] = config["weight_decay"]

        # Initialize step from checkpoint
        step = checkpoint_dict["epoch"] + 1
    else:
        step = 0

    while True:
        model.train()
        train_epoch_steps = 0
        train_loss_epoch = 0
        # Training loop with tqdm progress bar
        for batch in tqdm(train_loader, desc="Training", leave=False):
            # for index, batch in enumerate(train_loader):

            optimizer.zero_grad()
            x, labels = batch
            x = x.to(device)

            # Forward pass
            x_hat, mean, logvar = model(x)
            loss = loss_function(x, x_hat, mean, logvar)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            train_loss_epoch += loss.item()
            train_epoch_steps += 1

        train_loss = train_loss_epoch / train_epoch_steps
        train_losses.append(train_loss)

        # Validation loop
        model.eval()
        with torch.no_grad():
            val_loss = 0
            val_epoch_steps = 0
            for batch in tqdm(val_loader, desc="Validating", leave=False):
                # for index, batch in enumerate(test_loader):
                x, labels = batch
                x = x.to(device)

                # Forward Pass
                x_hat, mean, logvar = model(x)
                loss = loss_function(x, x_hat, mean, logvar)
                val_loss += loss.item()
                val_epoch_steps += 1

            val_loss /= val_epoch_steps
            val_losses.append(val_loss)

            metrics = {"val_mse": val_loss, "train_mse": train_loss}

            print(
                f"Step {step}, Train Loss: {train_losses[-1]:.3e}, Val Loss: {val_losses[-1]:.3e}"
            )

        # model.train()

        # Save model checkpoint after every 'save_every' epochs
        # Every `checkpoint_interval` steps, checkpoint our current state.
        if step % config["checkpoint_interval"] == 0:
            with tempfile.TemporaryDirectory() as tmpdir:
                torch.save(
                    {
                        "epoch": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "train_loss": train_losses[-1],
                        "val_loss": val_losses[-1],
                    },
                    os.path.join(tmpdir, "checkpoint.pt"),
                )
                train.report(metrics, checkpoint=Checkpoint.from_directory(tmpdir))
        else:
            train.report(metrics)

        step += 1

    # print("Training completed. Final model saved successfully!")
    # Save encoder and decoder sep


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--experiment", type=str, required=True, help="Experiment name")

    parser.add_argument(
        "--perturb-interval", type=int, required=True, help="PBT perturbation interval"
    )
    parser.add_argument(
        "--population-size",
        type=int,
        required=True,
        default=2,
        help="Number of parallel trials during PBT",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        required=True,
        default=2,
        help="Number of concurent PBT trials to run",
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=2000,  ##
        help="Number of batches to yield per epochs",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=10000,
        help="Maximum number of epochs to run during PBT (for each trial)",
    )
    parser.add_argument(
        "--ray-tune-checkpoint",
        type=str,
        help="Path to a previous ray tune experiment that should be resumed",
    )
    parser.add_argument("--use-cached-dataset", action="store_true", default=False)
    args = parser.parse_args()

    ## Currently hardcoded to run on multiple cpus
    num_cores = psutil.cpu_count() - 2
    torch.set_num_threads(num_cores // args.concurrency)

    ## Device Configuration
    has_gpu = torch.cuda.is_available()
    has_mps = torch.backends.mps.is_built()
    device = (
        "mps"
        if torch.backends.mps.is_built()
        else "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    # ## Hard coded at the moment to use multiple cpus
    # device = "cpu"

    # Get number of GPUs available
    gpu_count = torch.cuda.device_count() if has_gpu else 0
    print(f"Python Platform: {platform.platform()}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"GPU Availability      : {'AVAILABLE' if has_gpu else 'NOT AVAILABLE'}")
    print(f"MPS (Apple Metal)     : {'AVAILABLE' if has_mps else 'NOT AVAILABLE'}")
    print(f"Target Device         : {device}")
    print(f"Number of GPUs        : {gpu_count}")
    if ray.is_initialized():
        ray.shutdown()
    ray.init()

    if args.ray_tune_checkpoint:
        checkpoint_path = Path(args.ray_tune_checkpoint).expanduser().resolve()
        print(f"Restoring from checkpoint: {checkpoint_path}")
        tuner = tune.Tuner.restore(
            str(checkpoint_path),
            tune.with_resources(
                train_vae,
                resources={
                    "cpu": num_cores // args.concurrency,
                    "gpu": 1 if device.startswith("cuda") else 0,
                },
            ),
            resume_errored=True,
        )
    else:
        tuner = tune.Tuner(
            tune.with_resources(
                train_vae,
                resources={
                    "cpu": num_cores // args.concurrency,
                    "gpu": 1 if device.startswith("cuda") else 0,
                },
            ),
            run_config=train.RunConfig(
                name=args.experiment,
                stop={"training_iteration": args.max_epochs},
            ),
            tune_config=tune.TuneConfig(
                scheduler=PB2(
                    time_attr="training_iteration",
                    metric="val_mse",
                    mode="min",
                    perturbation_interval=args.perturb_interval,
                    hyperparam_bounds={
                        "learning_rate": [1e-5, 1e-2],
                        "batch_size": [32, 64],
                        "latent_dim": [12, 48],
                        "num_layers": [2, 4],
                    },
                ),
                num_samples=args.population_size,  # can be hardcoded to the number of trial or some multiple of population_size
                # max_concurrent_trials=args.population_size,  # args.population_size , # args.concurrency,  ## args.population_size uses all the cores at the sametime
            ),
            param_space={
                "learning_rate": tune.uniform(1e-5, 1e-2),
                "batch_size": tune.qrandint(32, 64, 4),
                "latent_dim": tune.qrandint(12, 32, 4),
                "num_layers": tune.qrandint(2, 4, 1),
                "checkpoint_interval": args.perturb_interval,
            },
        )

    try:
        result_grid = tuner.fit()
    except KeyboardInterrupt:
        pass

    best_result = result_grid.get_best_result(metric="val_mse", mode="min")
    print(f"{best_result.checkpoint=}")
    print(f"{best_result.metrics=}")

    # # Assuming train_loader and test_loader are defined elsewhere
    # latent_means, latent_logvars, labels = train_vae()

    # #Folder to save the VAE outputs for later use
    # VAE_OUTPUTS = SAVED_MODEL_PATH/ "VAE_outputs/"
    # VAE_OUTPUTS.mkdir(parents=True,exist_ok=True)

    # # Saving latent means and variances to disk
    # np.save(VAE_OUTPUTS / 'latent_means.npy', latent_means)
    # np.save(VAE_OUTPUTS /'latent_logvars.npy', latent_logvars)
    # np.save(VAE_OUTPUTS / 'labels.npy', labels)

    # python VAE_Hyper_Tune.py --experiment "Test" --perturb-interval 2  --population-size 4 --concurrency 2  --max-epochs 500
