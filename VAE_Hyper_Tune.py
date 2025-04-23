"""
This code is used for tuning the hyperparamter for the VAE code
Resources : Multi-GPU and Multi-CPU

"""

import argparse
import os
import tempfile
from pathlib import Path
import random
import numpy as np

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
from nn_utils.get_loaders import get_the_dataloaders

# from python_utils.constant import get_device
from python_utils.visual import make_grid, show
from ray import train, tune
from ray.tune import Checkpoint
from ray.tune.schedulers.pb2 import PB2  # PopulationBasedTraining
from torch.optim import Adam
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from python_utils.validate_config import validate_vae_config


# Get visible devices from environment or set them
visible_gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "")
num_available_gpus = torch.cuda.device_count()
print(f"Available GPUs: {num_available_gpus}, CUDA_VISIBLE_DEVICES={visible_gpus}")

# Initialize Ray with proper GPU visibility
if not ray.is_initialized():
    ray.init(num_gpus=num_available_gpus)


# Set random seed for reproducibility
def set_seed(seed_value):
    torch.manual_seed(seed_value)
    np.random.seed(seed_value)
    random.seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_vae_with_tune(config):

    parser = argparse.ArgumentParser()
    args = parser.parse_args([])
    args.fixed_seed = 42  # Hardcoding the seed for reproducibility
    args.batch_size = config.get("batch_size", 32)

    # set_seed(args.fixed_seed)

    train_loader, val_loader, test_loader = get_the_dataloaders(args)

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
        try:
            with checkpoint.as_directory() as checkpoint_dir:
                checkpoint_path = os.path.join(checkpoint_dir, "checkpoint.pt")
                if os.path.exists(checkpoint_path):
                    checkpoint_dict = torch.load(checkpoint_path)

                    # Load model and optimizer states
                    model.load_state_dict(checkpoint_dict["model_state_dict"])
                    optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])

                    # # Adjust learning rate from config
                    # if "learning_rate" in config:
                    #     for param_group in optimizer.param_groups:
                    #         param_group["lr"] = config["learning_rate"]

                    # Load step
                    epoch = checkpoint_dict.get("epoch", 0) + 1
                else:
                    print(f"Warning: Checkpoint file not found at {checkpoint_path}")
                    epoch = 0
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            import traceback

            traceback.print_exc()
            epoch = 0
    else:
        epoch = 0

    try:
        max_epochs = config.get("max_epochs", 100)
        # checkpoint_interval = config.get("checkpoint_interval", 5)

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
                if train_epoch_steps % 5 == 0:
                    print(
                        f"Train Steps ({train_epoch_steps}/{len(train_loader)}), "
                        f"Train Loss: {loss:.3f}%, "
                    )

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
                    v_loss = loss_function(x, x_hat, mean, logvar)

                    val_loss_epoch += v_loss.item()
                    val_epoch_steps += 1

                    if train_epoch_steps % 5 == 0:
                        print(
                            f"Val Steps ({val_epoch_steps}/{len(val_loader)}), "
                            f"Train Loss: {v_loss:.3f}%, "
                        )
                        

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
            try:
                if epoch % config["checkpoint_interval"] == 0:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        ckpt_path = os.path.join(tmpdir, "checkpoint.pt")
                        torch.save(
                            {
                                "epoch": epoch,
                                "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "train_loss": train_loss,
                                "val_loss": val_loss,
                            },
                            ckpt_path,
                        )
                        tune.report(
                            metrics, checkpoint=Checkpoint.from_directory(tmpdir)
                        )
                else:
                    tune.report(metrics)
            except Exception as e:
                print(f"Error saving checkpoint or reporting metrics: {e}")
                import traceback

                traceback.print_exc()
                try:
                    tune.report(metrics)
                except Exception as report_err:
                    print(f"Failed to report metrics: {report_err}")

            epoch += 1

    except Exception as e:
        print(f"Fatal error during training: {e}")
        import traceback

        traceback.print_exc()
        try:
            tune.report(
                {"val_mse": val_loss, "train_mse": train_loss}
            )
        except Exception:
            pass

    print("Training completed. Final model saved successfully!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--experiment", type=str, required=True, help="Experiment name")

    parser.add_argument(
        "--perturb-interval", type=int, required=True, help="PBT perturbation interval"
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=100,
        help="Number of parallel trials during PBT",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Number of concurent PBT trials to run",
    )

    parser.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="Maximum number of epochs to run during PBT (for each trial)",
    )
    parser.add_argument(
        "--ray_tune_checkpoint",
        type=str,
        help="Path to a previous ray tune experiment that should be resumed",
    )
    args = parser.parse_args()

    # Seed for reproducibility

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
                        "learning_rate": [1e-4, 1e-2],
                        "batch_size": [32, 128],
                        "latent_dim": [16, 48],
                        "num_layers": [2, 4],
                        "base_channels": [32, 64],  # Can be changed to any value
                    },
                ),
                num_samples=args.population_size,  # can be hardcoded to the number of trial or some multiple of population_size
                # max_concurrent_trials=args.population_size,  # args.population_size , # args.concurrency,  ## args.population_size uses all the cores at the sametime
            ),
            param_space={
                "learning_rate": tune.choice([1e-4, 1e-3]),
                "batch_size": tune.qrandint(32, 129, 32),
                "latent_dim": tune.qrandint(16, 49, 8),
                "num_layers": tune.qrandint(2, 5, 1),
                "base_channels": tune.qrandint(32, 65, 16),
                "checkpoint_interval": args.perturb_interval,
                "max_epochs": args.max_epochs,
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
    # Resuming the experiment after stopping it (manually):
    # python VAE_Hyper_Tune.py --experiment "Planet_VAE_T1" --perturb-interval 50 --population-size 100 --concurrency 4  --ray_tune_checkpoint ~/ray_results/Planet_VAE_T1
