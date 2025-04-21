"""
This code is used for tuning the hyperparamter for the VAE code
Resources : Multi-GPU and Multi-CPU

"""

import argparse
import os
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
from python_utils.constant import device

# from python_utils.constant import get_device
from python_utils.visual import make_grid, show
from ray import train, tune
from ray.train import Checkpoint
from ray.tune.schedulers.pb2 import PB2  # PopulationBasedTraining
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm


# Get visible devices from environment or set them
visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
num_available_gpus = torch.cuda.device_count()
print(f"Available GPUs: {num_available_gpus}, CUDA_VISIBLE_DEVICES={visible_gpus}")

# Initialize Ray with proper GPU visibility
if not ray.is_initialized():
    ray.init(num_gpus=num_available_gpus)


def train_vae_with_tune(config):

    # Create the dataset
    transform = TransformPipeline()
    dataset = CustomImageDataset(
        base_dir=DATA_PATH, csv_file=LABEL_PATH, transform=transform
    )

    # Save the training, validation, and testing datasets for later use (Optional)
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
        and config.get("use_cached_dataset", False)
    ):
        assert all(k in split_data_paths for k in ("train", "val", "test"))
        print("INFO: Loading cached datasets.")
        train_dataset = torch.load(split_data_paths["train"])
        val_dataset = torch.load(split_data_paths["val"])
        test_dataset = torch.load(split_data_paths["test"])
        
        # Get split sizes from loaded datasets
        train_size = len(train_dataset)
        val_size = len(val_dataset)
        test_size = len(test_dataset)

    else:
        print("INFO: Splitting data and saving to disk.")

        # 80% train, 10% val, 10% test split
        train_size = int(0.1 * len(dataset))
        val_size = int(0.1 * len(dataset))
        test_size = len(dataset) - train_size - val_size

        # Split dataset
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )

        # Save datasets as .pt files
        torch.save(train_dataset, split_data_paths["train"])
        torch.save(val_dataset, split_data_paths["val"])
        torch.save(test_dataset, split_data_paths["test"])

        print("INFO: Datasets saved as .pt files.")

    print(f"INFO: Dataset split - Train: {train_size}, Val: {val_size}, Test: {test_size}")

    # ====== Create DataLoader instances ================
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

    # ============ MODEL CONFIGURATION =====================

    # Check for existing checkpoint
    checkpoint = tune.get_checkpoint()

    # Model config extraction
    model_config = {
        "latent_dim": config.get("latent_dim", 16),
        "num_layers": config.get("num_layers", 2),
        "base_channels": config.get("base_channels", 32),
    }

    # Initialize the model
    model = VAE_DPNNET(model_config).to(device)

    # Optimizer setup
    optimizer = Adam(model.parameters(), lr=config.get("learning_rate", 1e-5))

    # Initialize tracking variables
    train_losses = []
    val_losses = []
    epoch = 0

    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_path = os.path.join(checkpoint_dir, "checkpoint.pt")
            if os.path.exists(checkpoint_path):
                checkpoint_dict = torch.load(checkpoint_path)

                # Load model and optimizer states
                model.load_state_dict(checkpoint_dict["model_state_dict"])
                optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])

                # Adjust learning rate from config
                if "learning_rate" in config:
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = config["learning_rate"]

                # Load step
                epoch = checkpoint_dict.get("epoch", 0) + 1

    try:
        max_epochs = config.get("max_epochs", 200)
        checkpoint_interval = config.get("checkpoint_interval", 5)

        while epoch < max_epochs:
            model.train()
            train_loss_epoch = 0.0
            train_epoch_steps = 0

            for batch in train_loader:
                optimizer.zero_grad()
                x, labels = batch
                x = x.to(device)

                # Forward + Backward
                x_hat, mean, logvar = model(x)
                loss = loss_function(x, x_hat, mean, logvar)
                loss.backward()
                optimizer.step()

                train_loss_epoch += loss.item()
                train_epoch_steps += 1

            train_loss = train_loss_epoch / train_epoch_steps
            train_losses.append(train_loss)

            # Validation
            model.eval()
            val_loss_epoch = 0.0
            val_epoch_steps = 0
            with torch.no_grad():
                for batch in val_loader:
                    x, labels = batch
                    x = x.to(device)

                    x_hat, mean, logvar = model(x)
                    loss = loss_function(x, x_hat, mean, logvar)

                    val_loss_epoch += loss.item()
                    val_epoch_steps += 1

            val_loss = val_loss_epoch / val_epoch_steps
            val_losses.append(val_loss)

            metrics = {
                "train_mse": train_loss,
                "val_mse": val_loss,
            }

            print(
                f"Epoch {epoch}, Train Loss: {train_loss:.3e}, Val Loss: {val_loss:.3e}"
            )

            # Checkpointing
            if epoch % checkpoint_interval == 0:
                with tempfile.TemporaryDirectory() as tmpdir:
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                        },
                        os.path.join(tmpdir, "checkpoint.pt"),
                    )
                    train.report(metrics, checkpoint=Checkpoint.from_directory(tmpdir))
            else:
                train.report(metrics)

            epoch += 1

        print("Training completed. Final model saved successfully!")

    except Exception as e:
        print(f"Training failed due to: {str(e)}")
        raise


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
        default=100,
        help="Number of parallel trials during PBT",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        required=True,
        default=4,
        help="Number of concurent PBT trials to run",
    )

    parser.add_argument(
        "--max_epochs",
        type=int,
        default=200,
        help="Maximum number of epochs to run during PBT (for each trial)",
    )
    parser.add_argument(
        "--ray_tune_checkpoint",
        type=str,
        help="Path to a previous ray tune experiment that should be resumed",
    )
    parser.add_argument("--use_cached_dataset", action="store_true", default=False)
    args = parser.parse_args()

    # ========= Resource Allocation =============================

    # Define CPU allocation
    cpu_per_trial = 1  # Minimal CPU allocation if using GPUs
    if not device.startswith("cuda"):
        # Only use multiple CPUs if not using GPU
        cpu_per_trial = max(1, (psutil.cpu_count() - 20) // args.concurrency)

    # Dynamically adjust GPU allocation per trial
    if num_available_gpus > 1:
        gpu_per_trial = 1  # One GPU per trial
    else:
        trials_per_gpu = 2
        gpu_per_trial = (
            1.0 / trials_per_gpu
        )  # Shared GPU for multiple trials only on local 1 GPU systems

    if not ray.is_initialized():
        ray.init()

    if args.ray_tune_checkpoint:
        checkpoint_path = Path(args.ray_tune_checkpoint).expanduser().resolve()
        print(f"Restoring from checkpoint: {checkpoint_path}")
        tuner = tune.Tuner.restore(
            str(checkpoint_path),
            tune.with_resources(
                train_vae_with_tune,
                resources={
                    "cpu": cpu_per_trial,
                    "gpu": gpu_per_trial,
                },
            ),
            resume_errored=True,
        )
    else:
        tuner = tune.Tuner(
            tune.with_resources(
                train_vae_with_tune,
                resources={
                    "cpu": cpu_per_trial,
                    "gpu": gpu_per_trial,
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
                        # "learning_rate": [1e-4, 1e-2],
                        "batch_size": [32, 128],
                        "latent_dim": [16, 48],
                        "num_layers": [2, 4],
                        "base_channels": [48, 80],  # Can be changed to any value
                    },
                ),
                num_samples=args.population_size,  # can be hardcoded to the number of trial or some multiple of population_size
                # max_concurrent_trials=args.population_size,  # args.population_size , # args.concurrency,  ## args.population_size uses all the cores at the sametime
            ),
            param_space={
                "learning_rate": tune.choice[(1e-4,1e-3,1e-2)],
                "batch_size": tune.qrandint(32, 128, 32),
                "latent_dim": tune.qrandint(16, 48, 8),
                "num_layers": tune.qrandint(2, 4, 1),
                "base_channels": tune.qrandint(
                    48, 80, 16
                ),  # Can be changed to any value
                "checkpoint_interval": args.perturb_interval, # tune.choice(["sin", "gelu", "tanh", "none"]),
                "max_epochs": args.max_epochs,  # Pass max_epochs to config
                "use_cached_dataset": args.use_cached_dataset,  # important to pass the cached dataset
            },
        )

    try:
        result_grid = tuner.fit()
    except KeyboardInterrupt:
        print("Training interrupted by user")
        pass
    except Exception as e:
        print(f"Error during tuning: {e}")
        import traceback

        traceback.print_exc()

    try:
        best_result = result_grid.get_best_result(metric="val_mse", mode="min")
        print(f"{best_result.checkpoint=}")
        print(f"{best_result.metrics=}")
    except Exception as e:
        print(f"Error getting best result: {e}")

    ## To run the script
    # First time running the experiment:
    # python VAE_Hyper_Tune.py --experiment "Planet_VAE_T1" --perturb-interval 50 --population-size 100 --concurrency 4  
    # Running the expermiment when the training, Validation data is already prepared
    # python VAE_Hyper_Tune.py --experiment "Planet_VAE_T1" --perturb-interval 50 --population-size 100 --concurrency 4  --use_cached_dataset
    # Resuming the experiment after stopping it (manually):
    # python VAE_Hyper_Tune.py --experiment "Planet_VAE_T1" --perturb-interval 50 --population-size 100 --concurrency 4  --use_cached_dataset --ray_tune_checkpoint ~/ray_results/Planet_VAE_T1
