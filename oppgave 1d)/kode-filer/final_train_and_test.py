
import json
import random
from pathlib import Path

import numpy as np
import torch
import pandas as pd

from dataset import get_dataloaders
from models import get_model
from evaluate import train_and_test


# --------------------------------------------------
# Settings
# --------------------------------------------------

SEED = 42

MAX_EPOCHS = 10
PATIENCE = 3

DEVICE = torch.device("cpu")

NUM_TORCH_THREADS = 4

torch.set_num_threads(NUM_TORCH_THREADS)
torch.set_num_interop_threads(1)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR.parent / "results"

# Best configurations from Ray Tune
MODEL_CONFIGS = {
    "resnet18": (
        RESULTS_DIR / "resnet-18"
        / "best_resnet18_config_optimized_v3.json"
    ),

    "mobilenet_v3": (
        RESULTS_DIR / "mobilenet_v3"
        / "best_mobilenet_v3_config.json"
    ),

    "efficientnet_b0": (
        RESULTS_DIR / "efficientnet_b0"
        / "best_efficientnet_b0_config.json"
    )
}


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# Train and evaluate all models
# --------------------------------------------------

def main():

    set_seed()

    all_results = []

    for model_name, config_path in MODEL_CONFIGS.items():

        print("\n" + "=" * 60)
        print(f"STARTING FINAL TRAINING: {model_name}")
        print("=" * 60)

        # Load best hyperparameters
        with open(config_path, "r") as file:
            config = json.load(file)

        print("\nSelected hyperparameters:")
        print(config)

        # Load data using selected batch size
        train_loader, val_loader, test_loader = get_dataloaders(
            batch_size=config["batch_size"]
        )

        # Load pretrained model
        model = get_model(
            model_name=model_name,
            pretrained=True
        )

        model = model.to(DEVICE)

        # Train and evaluate
        result = train_and_test(
            model=model,
            model_name=model_name,
            initialization="pretrained",
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=DEVICE,
            learning_rate=config["learning_rate"],
            weight_decay=config["weight_decay"],
            epochs=MAX_EPOCHS,
            patience=PATIENCE
        )

        all_results.append(result)

        print("\nFinished:", model_name)
        print("Test accuracy:", result["test_accuracy"])
        print("Test loss:", result["test_loss"])

    # Save combined results
    results_df = pd.DataFrame(all_results)

    output_path = RESULTS_DIR / "final_model_comparison.csv"

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("ALL MODELS COMPLETED")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
