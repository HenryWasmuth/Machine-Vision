
from pathlib import Path
import pandas as pd


# Path to ResNet18 Ray Tune results
RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "resnet-18"
    / "resnet18_tuning_optimized_v3"
)


# Find all trial progress files
progress_files = list(RESULTS_DIR.rglob("progress.csv"))

if not progress_files:
    raise FileNotFoundError(
        f"No progress.csv files found in {RESULTS_DIR}"
    )


# Collect the final result from each trial
trial_results = []

for file in progress_files:

    df = pd.read_csv(file)

    if df.empty:
        continue

    # Keep the final reported epoch
    best_row = df.iloc[-1].copy()

    # Add trial name
    best_row["trial_name"] = file.parent.name

    trial_results.append(best_row)


# Combine all trials
results_df = pd.DataFrame(trial_results)

# Save CSV
output_path = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "resnet-18"
    / "resnet18_all_trials.csv"
)

results_df.to_csv(output_path, index=False)

print("\nResNet18 results successfully exported!")
print(f"Number of trials: {len(results_df)}")
print(f"Saved to: {output_path}")

print("\nFinal trial results:")
print(
    results_df[
        [
            "trial_name",
            "training_iteration",
            "learning_rate",
            "weight_decay",
            "batch_size",
            "val_accuracy",
            "val_loss"
        ]
    ].to_string(index=False)
)
