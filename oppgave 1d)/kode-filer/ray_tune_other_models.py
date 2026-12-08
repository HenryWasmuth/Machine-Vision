
import random
import json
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

torch.set_num_threads(NUM_TORCH_THREADS)
torch.set_num_interop_threads(1)

# Paths
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# General training function
# --------------------------------------------------

def train_model(config, model_name):

    set_seed()

    # Load data
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=config["batch_size"]
    )

    # Load pretrained model
    model = get_model(
        model_name=model_name,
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
# Run hyperparameter tuning for one model
# --------------------------------------------------

def run_tuning(model_name):

    print("\n" + "=" * 60)
    print(f"STARTING HYPERPARAMETER TUNING: {model_name}")
    print("=" * 60)

    # Search space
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

    # Create model-specific training function
    trainable = tune.with_parameters(
        train_model,
        model_name=model_name
    )

    # Allocate CPU resources
    trainable = tune.with_resources(
        trainable,
        {"cpu": NUM_TORCH_THREADS}
    )

    # Experiment name
    experiment_name = f"{model_name}_tuning_optimized"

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
            name=experiment_name,
            storage_path=str(RESULTS_DIR)
        )
    )

    # Run hyperparameter tuning
    results = tuner.fit()

    # Find best trial
    best_result = results.get_best_result(
        metric="val_accuracy",
        mode="max"
    )

    # Print results
    print("\n========== BEST RESULT ==========")
    print(f"Model: {model_name}")

    print("\nBest hyperparameters:")
    print(best_result.config)

    print("\nBest validation accuracy:")
    print(best_result.metrics["val_accuracy"])

    print("\nBest validation loss:")
    print(best_result.metrics["val_loss"])

    # Save best configuration
    best_config_path = (
        RESULTS_DIR / f"best_{model_name}_config.json"
    )

    with open(best_config_path, "w") as file:
        json.dump(best_result.config, file, indent=4)

    # Save all trial results
    results_df = results.get_dataframe()

    results_csv_path = (
        RESULTS_DIR / f"{model_name}_all_trials.csv"
    )

    results_df.to_csv(results_csv_path, index=False)

    print(f"\nBest configuration saved to: {best_config_path}")
    print(f"All trial results saved to: {results_csv_path}")

    print(f"\nFINISHED TUNING: {model_name}")


# --------------------------------------------------
# Main function
# --------------------------------------------------

def main():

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

        # First: MobileNetV3
        run_tuning("mobilenet_v3")

        # Second: EfficientNet-B0
        run_tuning("efficientnet_b0")

        print("\n" + "=" * 60)
        print("ALL MODEL TUNING COMPLETED!")
        print("=" * 60)

    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
