
import random
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

import ray
from ray import tune
from ray.tune import RunConfig
from ray.tune.schedulers import ASHAScheduler

from dataset import get_dataloaders
from models import get_model
from evaluate import train_one_epoch, evaluate_model


# --------------------------------------------------
# Settings
# --------------------------------------------------

SEED = 42

MAX_EPOCHS = 5
NUM_SAMPLES = 10

# CPU settings
NUM_RAY_CPUS = 8
NUM_TORCH_THREADS = 4

DEVICE = torch.device("cpu")

# Configure PyTorch CPU usage
torch.set_num_threads(NUM_TORCH_THREADS)
torch.set_num_interop_threads(1)

# Results directory
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Dataset directory (original project location)
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# Training function for Ray Tune
# --------------------------------------------------

def train_resnet18(config):

    set_seed()

    # Load data with selected batch size
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=config["batch_size"]
    )

    # Load pretrained ResNet18
    model = get_model(
        model_name="resnet18",
        pretrained=True
    )

    model = model.to(DEVICE)

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    # Training loop
    for epoch in range(MAX_EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE
        )

        val_loss, val_accuracy, _, _ = evaluate_model(
            model,
            val_loader,
            criterion,
            DEVICE
        )

        # Report results to Ray Tune
        tune.report({
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

    # Hyperparameter search space
    search_space = {
        "learning_rate": tune.loguniform(1e-4, 1e-2),
        "weight_decay": tune.loguniform(1e-6, 1e-3),
        "batch_size": tune.choice([16, 32, 64])
    }

    # ASHA scheduler
    scheduler = ASHAScheduler(
        metric="val_accuracy",
        mode="max",
        max_t=MAX_EPOCHS,
        grace_period=2,
        reduction_factor=2
    )

    # Start Ray
    ray.init(
        num_cpus=NUM_RAY_CPUS,
        include_dashboard=False,
        ignore_reinit_error=True,
        runtime_env={
            "working_dir": str(Path(__file__).resolve().parent),
            "env_vars": {
                "MACHINE_VISION_DATA_DIR": str(DATA_DIR)
            }
        }
    )

    try:

        # Allocate CPU resources to each trial
        trainable = tune.with_resources(
            train_resnet18,
            {"cpu": NUM_TORCH_THREADS}
        )

        # Configure tuner
        tuner = tune.Tuner(
            trainable,

            param_space=search_space,

            tune_config=tune.TuneConfig(
                scheduler=scheduler,
                num_samples=NUM_SAMPLES,
                max_concurrent_trials=1
            ),

            run_config=RunConfig(
                name="resnet18_tuning_optimized_v3",
                storage_path=str(RESULTS_DIR)
            )
        )

        # Run hyperparameter tuning
        results = tuner.fit()

        # Find best trial based on validation accuracy
        best_result = results.get_best_result(
            metric="val_accuracy",
            mode="max"
        )

        # Print best results
        print("\n========== BEST RESNET18 RESULT ==========")

        print("\nBest hyperparameters:")
        print(best_result.config)

        print("\nBest validation accuracy:")
        print(best_result.metrics["val_accuracy"])

        print("\nBest validation loss:")
        print(best_result.metrics["val_loss"])

        # Save best configuration
        best_config_path = (
            RESULTS_DIR / "best_resnet18_config_optimized_v3.json"
        )

        with open(best_config_path, "w") as file:
            json.dump(best_result.config, file, indent=4)

        print(f"\nBest configuration saved to: {best_config_path}")

    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
