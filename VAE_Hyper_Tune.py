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
from nn_utils.customer_loader import CustomImageDataset
from nn_utils.image_transform import TransformPipeline
from nn_utils.loss import loss_function
from nn_utils.network import ImprovedVAE
from python_utils.path import DATA_PATH, LABEL_PATH, SAVED_MODEL_PATH

# from python_utils.constant import get_device
from python_utils.visual import make_grid, show
from ray import train, tune
from ray.train import Checkpoint
from ray.tune.schedulers.pb2 import PB2  # PopulationBasedTraining
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def train_vae(config):

    # Create the dataset
    transform = TransformPipeline()
    dataset = CustomImageDataset(
        base_dir=DATA_PATH, csv_file=LABEL_PATH, transform=transform
    )

    # Split dataset into train and test sets
    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size]
    )

    # #Hyperparameters:
    # learning_rate = 1e-3
    epochs = 5
    # batch_size = 32  # Adjust based on your GPU/CPU memory

    # Create DataLoader instances
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=True,
        num_workers=0,
    )  # Set num_workers to 0
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=False,
        num_workers=0,
    )  # Set num_workers to 0

    # ### Device Configuration
    # device = get_device()

    # Initialize the model and send to device
    model = ImprovedVAE(image_channels=3, latent_dim=32).to(device)

    # Optimizer setup
    optimizer = Adam(model.parameters(), config.get("learning_rate", 1e-5))

    # model = VAE_DPNNET(config)
    start_epoch = 0
    train_losses = []
    val_losses = []
    # If `train.get_ch
    checkpoint = train.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_dict = torch.load(os.path.join(checkpoint_dir, "checkpoint.pt"))

        # Load model state and iteration step from checkpoint.
        model.load_state_dict(checkpoint_dict["model_state_dict"])
        # Load optimizer state (needed since we're using momentum),
        # then set the `lr` and `momentum` according to the config.
        optimizer.load_state_dict(checkpoint_dict["optimizer_state_dict"])
        for param_group in optimizer.param_groups:
            if "learning_rate" in config:
                param_group["learning_rate"] = config["learning_rate"]
            if "weight_decay" in optimizer.param_groups:
                param_group["weight_decay"] = config["weight_decay"]

        # Note: Make sure to increment the checkpointed step by 1 to get the current step.
        last_step = checkpoint_dict["epoch"]
        step = last_step + 1

    while True:
        model.train()
        epoch_steps = 0
        train_loss_epoch = 0
        # Training loop with tqdm progress bar
        for batch in tqdm(train_loader, desc="Training", leave=False):
        # for index, batch in enumerate(train_loader):
            epoch_steps += 1
            optimizer.zero_grad()
            x, labels = batch
            x = x.to(device)
            x_hat, mean, logvar = model(x)
            loss = loss_function(x, x_hat, mean, logvar)
            loss.backward()
            optimizer.step()

            train_loss_epoch += loss.item()

        train_loss = train_loss_epoch / epoch_steps
        train_losses.append(train_loss)

        # Validation loop
        model.eval()
        with torch.no_grad():
            val_loss = 0
            val_batches = 0
            for batch in tqdm(test_loader, desc="Validating", leave=False):
            # for index, batch in enumerate(test_loader):
                x, labels = batch
                x = x.to(device)
                x_hat, mean, logvar = model(x)
                loss = loss_function(x, x_hat, mean, logvar)
                val_loss += loss.item()
                val_batches += 1
            val_loss /= val_batches
            metrics = {"val_mse": val_loss, "train_mse": train_loss}
            val_losses.append(val_loss)
            print(
                f"Epoch_steps {epoch_steps}, Train Loss: {train_losses[-1]:.3e}, Val Loss: {val_losses[-1]:.3e}"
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
        train_loss_epoch = 0
        epoch_steps = 0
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
   
    # device = "cpu"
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
                train_vae, resources={"cpu": num_cores // args.concurrency, "gpu": 1}
            ),
            resume_errored=True,
        )
    else:
        tuner = tune.Tuner(
            tune.with_resources(
                train_vae, resources={"cpu": num_cores // args.concurrency, "gpu": 1}
            ),
            run_config=train.RunConfig(
                name=args.experiment,
                # stop=lambda _, result: result["training_iteration"] >= args.max_epochs,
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
                        # "dropout": [0.01, 0.5],
                        # "weight_decay": [1e-8, 1e-6],
                    },
                ),
                num_samples=args.population_size,  # can be hardcoded to the number of trial or some multiple of population_size
                # max_concurrent_trials=args.population_size,  # args.population_size , # args.concurrency,  ## args.population_size uses all the cores at the sametime
            ),
            param_space={
                "learning_rate": tune.uniform(1e-5, 1e-2),
                "batch_size": tune.qrandint(32, 64, 4),
                # "dropout": tune.uniform(0.01, 0.5),
                # "weight_decay": tune.uniform(1e-8, 1e-6),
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
