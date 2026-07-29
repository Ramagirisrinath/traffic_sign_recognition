"""Train the SE-CNN traffic sign recognition model."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import (
    CSVLogger,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tqdm.keras import TqdmCallback

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.se_cnn import build_se_cnn  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for model training."""
    parser = argparse.ArgumentParser(description="Train SE-CNN on traffic sign images.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size.")
    return parser.parse_args()


def build_generators(batch_size: int):
    """Create train and validation image data generators."""
    train_dir = PROJECT_ROOT / "dataset" / "train"
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=False,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
        validation_split=0.2,
    )

    train_generator = datagen.flow_from_directory(
        train_dir,
        target_size=(64, 64),
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )
    validation_generator = datagen.flow_from_directory(
        train_dir,
        target_size=(64, 64),
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42,
    )
    return train_generator, validation_generator


def save_class_names(class_indices: dict[str, int]) -> list[str]:
    """Persist class names in model-output order."""
    class_names = [name for name, _ in sorted(class_indices.items(), key=lambda item: item[1])]
    with (PROJECT_ROOT / "class_names.pkl").open("wb") as file:
        pickle.dump(class_names, file)
    return class_names


def plot_training_history(history: tf.keras.callbacks.History) -> None:
    """Save dark-themed training accuracy and loss charts."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#0F172A")

    axes[0].plot(history.history.get("accuracy", []), label="Train Accuracy", color="#38BDF8")
    axes[0].plot(
        history.history.get("val_accuracy", []),
        label="Validation Accuracy",
        color="#22C55E",
    )
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    axes[1].plot(history.history.get("loss", []), label="Train Loss", color="#F59E0B")
    axes[1].plot(history.history.get("val_loss", []), label="Validation Loss", color="#EF4444")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    for axis in axes:
        axis.set_facecolor("#1E293B")

    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "training_history.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run end-to-end model training."""
    args = parse_args()
    train_generator, validation_generator = build_generators(args.batch_size)
    class_names = save_class_names(train_generator.class_indices)

    model = build_se_cnn(num_classes=len(class_names))
    model.summary()

    callbacks = [
        ModelCheckpoint(
            str(PROJECT_ROOT / "model.h5"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(
            monitor="val_loss",
            patience=5,
            factor=0.5,
            min_lr=1e-6,
            verbose=1,
        ),
        CSVLogger(str(PROJECT_ROOT / "training_log.csv")),
        TqdmCallback(verbose=1),
    ]

    history = model.fit(
        train_generator,
        epochs=args.epochs,
        validation_data=validation_generator,
        callbacks=callbacks,
        verbose=0,
    )

    model.save(str(PROJECT_ROOT / "model.h5"))
    plot_training_history(history)

    train_accuracy = history.history.get("accuracy", [0.0])[-1]
    val_accuracy = history.history.get("val_accuracy", [0.0])[-1]
    val_loss = history.history.get("val_loss", [0.0])[-1]

    print(f"Final train accuracy: {train_accuracy:.4f}")
    print(f"Final validation accuracy: {val_accuracy:.4f}")
    print(f"Final validation loss: {val_loss:.4f}")


if __name__ == "__main__":
    main()
