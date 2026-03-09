import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_epochs(path: Path, run_id: str):
    """Load per-epoch metrics for a single run from ``epochs.csv``.

    Args:
        path (Path): Path to the epochs CSV file.
        run_id (str): Run identifier used to filter rows.

    Returns:
        list: Sorted list of per-epoch metric dictionaries.
    """
    rows = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["run_id"] == run_id:
                rows.append(
                    {
                        "epoch": int(row["epoch"]),
                        "train_loss": float(row.get("train_loss") or 0.0),
                        "val_loss": float(row.get("val_loss") or 0.0),
                        "train_acc": float(row.get("train_acc") or 0.0),
                        "val_acc": float(row.get("val_acc") or 0.0),
                    }
                )
    rows.sort(key=lambda x: x["epoch"])
    return rows


def plot_curves(rows, out_path: Path, title: str):
    """Plot training/validation loss and accuracy curves and save the figure.

    Args:
        rows (list): Per-epoch metric dictionaries.
        out_path (Path): Output image path.
        title (str): Figure title.
    """
    epochs = [r["epoch"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, [r["train_loss"] for r in rows], label="train_loss")
    axes[0].plot(epochs, [r["val_loss"] for r in rows], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, [r["train_acc"] for r in rows], label="train_acc")
    axes[1].plot(epochs, [r["val_acc"] for r in rows], label="val_acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.suptitle(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Saved plot: {out_path}")


def main():
    """Parse CLI arguments and generate training/validation curve plots.

    Raises:
        ValueError: If no rows are found for the given ``run_id``.
    """
    parser = argparse.ArgumentParser(description="Plot train/val curves from epochs.csv")
    parser.add_argument("--epochs-csv", type=str, default="results/experiments/epochs.csv")
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--out", type=str, default="results/experiments/plots/curve.png")
    parser.add_argument("--title", type=str, default="Training Curves")
    args = parser.parse_args()

    rows = load_epochs(Path(args.epochs_csv), args.run_id)
    if not rows:
        raise ValueError("No epoch rows found for the given run_id.")

    plot_curves(rows, Path(args.out), args.title)


if __name__ == "__main__":
    main()
