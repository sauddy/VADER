"""
THis code is used for tuning the hyperparamter for the VAE code
Resources : Multi-GPU and Multi-CPU

"""

import argparse
import os
import platform
import tempfile
from pathlib import Path

import pandas as pd
import psutil
import ray
import ray.data
import torch
from nn_utils.customer_loader import CustomImageDataset
from nn_utils.image_transform import TransformPipeline
from nn_utils.loss import loss_function
from nn_utils.network import VAE_DPNNET
from python_utils.path import DATA_PATH, LABEL_PATH, PROCESSED_DATA

# from python_utils.constant import get_device
from python_utils.visual import make_grid, show
from ray import train, tune
from ray.train import Checkpoint
from ray.tune.schedulers.pb2 import PB2  # PopulationBasedTraining
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm


def train_vae_with_tune(config):

    # Create the dataset
    transform = TransformPipeline()
    dataset = CustomImageDataset(
        base_dir=DATA_PATH, csv_file=LABEL_PATH, transform=transform
    )

    # Save the training, validation, and testing datasets for later use
    save_folder = PROCESSED_DATA / "split_data"
    save_folder.mkdir(parents=True, exist_ok=True)

    split_data_paths = {
        "train": save_folder / "train_dataset.pt",
        "val": save_folder / "val_dataset.pt",
        "test": save_folder / "test_dataset.pt",
    }

    # Check if datasets are already saved
    if (
        all(path.exists() for path in split_data_paths.values())
        and args.use_cached_dataset
    ):
        print("INFO: Loading cached datasets.")
        train_dataset = torch.load(split_data_paths["train"])
        val_dataset = torch.load(split_data_paths["val"])
        test_dataset = torch.load(split_data_paths["test"])
    else:
        print("INFO: Splitting data and saving to disk.")

        # Define sizes for train, validation, and test splits
        train_size = int(0.8 * len(dataset))  # 80% for training
        val_size = int(0.1 * len(dataset))  # 10% for validation
        test_size = len(dataset) - train_size - val_size  # Remaining 10% for testing

        # Split dataset
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )

        # Save datasets as .pt files
        torch.save(train_dataset, split_data_paths["train"])
        torch.save(val_dataset, split_data_paths["val"])
        torch.save(test_dataset, split_data_paths["test"])

        print("INFO: Datasets saved as .pt files.")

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
    model = VAE_DPNNET(config).to(device)

    # Optimizer setup
    optimizer = Adam(model.parameters(), lr=config.get("learning_rate", 1e-5))

    train_losses = []
    val_losses = []

    # Check for existing checkpoint
    checkpoint = train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_dict = torch.load(os.path.join(checkpoint_dir, "checkpoint.pt"))

        # Load model state
        model_state_dict = checkpoint_dict["model_state_dict"]

        # Update model configuration if necessary
        updated_model_config = {
            "latent_dim": config.get("latent_dim", 16),
            "num_layers": config.get("num_layers", 2),
            "base_channels": config.get("base_channels", 32),
        }
        model = VAE_DPNNET(updated_model_config).to(device)
        model.load_state_dict(model_state_dict)

        # Load optimizer state
        optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])

        # Adjust learning rate if specified in config
        for param_group in optimizer.param_groups:
            if "learning_rate" in config:
                param_group["lr"] = config["learning_rate"]

        # Initialize step from checkpoint
        step = checkpoint_dict.get("epoch", 0) + 1

    else:
        # Initialize model and optimizer from scratch
        initial_model_config = {
            "latent_dim": config.get("latent_dim", 16),
            "num_layers": config.get("num_layers", 2),
            "base_channels": config.get("base_channels", 32),
        }
        model = VAE_DPNNET(initial_model_config).to(device)
        step = 0

    while True:
        model.train()
        train_epoch_steps = 0
        train_loss_epoch = 0
        # Training loop with tqdm progress bar
        # for batch in tqdm(train_loader, desc="Training", leave=False):
        for index, batch in enumerate(train_loader):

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
            # for batch in tqdm(val_loader, desc="Validating", leave=False):
            for index, batch in enumerate(val_loader):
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

    print("Training completed. Final model saved successfully!")


def save_best_model(best_result, file_path=None):
    # If no file_path is provided, use the default path inside PROCESSED_DATA
    if file_path is None:
        file_path = PROCESSED_DATA / "best_model.txt"

    # Save best model checkpoint and metrics to a text file
    with open(file_path, "w") as f:
        f.write(f"Best Model Checkpoint: {best_result.checkpoint}\n")
        f.write(f"Best Model Metrics: {best_result.metrics}\n")
        print(f"Best model saved to {file_path}")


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
                train_vae_with_tune,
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
                train_vae_with_tune,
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
                        "learning_rate": [1e-5, 1e-3],
                        "batch_size": [32, 128],
                        "latent_dim": [6, 24],
                        "num_layers": [2, 4],
                        "base_channels": [32, 64],  # Can be changed to any value
                    },
                ),
                num_samples=args.population_size,  # can be hardcoded to the number of trial or some multiple of population_size
                # max_concurrent_trials=args.population_size,  # args.population_size , # args.concurrency,  ## args.population_size uses all the cores at the sametime
            ),
            param_space={
                "learning_rate": tune.uniform(1e-5, 1e-3),
                "batch_size": tune.qrandint(32, 128, 8),
                "latent_dim": tune.qrandint(6, 24, 4),
                "num_layers": tune.qrandint(2, 4, 1),
                "base_channels": tune.qrandint(
                    32, 64, 8
                ),  # Can be changed to any value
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

    # try:
    #     result_grid = tuner.fit()
    # except KeyboardInterrupt:
    #     print("INFO: Process interrupted by user.")
    #     try:
    #         if result_grid:
    #             best_result = result_grid.get_best_result(metric="val_mse", mode="min")
    #             save_best_model(best_result)
    #     except Exception as e:
    #         print(f"INFO: Error saving the model after interruption: {e}")
    # except TimeoutError:
    #     print("Cluster timed out.")
    #     try:
    #         if result_grid:
    #             best_result = result_grid.get_best_result(metric="val_mse", mode="min")
    #             save_best_model(best_result)
    #     except Exception as e:
    #         print(f"INFO: Error saving the model after timeout: {e}")
    # except Exception as e:
    #     print(f"An unexpected error occurred: {e}")

    # if result_grid and hasattr(result_grid, "get_best_result"):
    #     try:
    #         best_result = result_grid.get_best_result(metric="val_mse", mode="min")
    #         print(f"INFO: Final Best Model Checkpoint: {best_result.checkpoint}")
    #         print(f"INFO: Final Best Model Metrics: {best_result.metrics}")
    #     except Exception as e:
    #         print(f"INFO: Error accessing final best result: {e}")
    # else:
    #     print("INFO: Result grid is invalid or missing.")

    ## To run the script
    # First time running the experiment:
    # python VAE_Hyper_Tune.py --experiment "Planet_VAE_T1" --perturb-interval 50  --population-size 100 --concurrency 2  --max-epochs 1000
    # Running the expermiment when the training, Validation data is already prepared
    # python VAE_Hyper_Tune.py --experiment "Planet_VAE_T1" --perturb-interval 50  --population-size 100 --concurrency 2  --max-epochs 1000 --use-cached-dataset
    # Resuming the experiment after stopping it (manually):
    # python VAE_Hyper_Tune.py --experiment "Planet_VAE_T1" --perturb-interval 50 --population-size 100 --concurrency 2   --max-epochs 1000 --use-cached-dataset --ray-tune-checkpoint ~/ray_results/Planet_VAE_T1
