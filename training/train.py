import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras import Input
from keras.callbacks import CSVLogger, EarlyStopping
from keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPool2D
from keras.models import Sequential, load_model
from keras.optimizers import Adam
from keras.utils import set_random_seed
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore[reportMissingImports]

from training.download import download_dataset
from training.prepare import prepare_dataset

PROJECT_ROOT = Path(__file__).parent.parent
RUN_NOTE_FILENAME = "run-note.txt"

random_seed = 42
image_size = (
    160,
    160,
)
color_mode = "rgb"
class_mode = "categorical"
batch_size = 32
no_of_epochs = 50

model_path = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "plant-disease-detection"
    / f"model-{image_size[0]}x{image_size[1]}-{color_mode}.keras"
)


def create_test_iterator(test_dir: Path):
    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    return test_datagen.flow_from_directory(
        test_dir,
        target_size=image_size,
        color_mode=color_mode,
        class_mode=class_mode,
        batch_size=batch_size,
        shuffle=False,
    )


def evaluate_saved_model(test_dir: Path) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"No trained model found at {model_path}")

    test_iterator = create_test_iterator(test_dir)

    labels = sorted(test_iterator.class_indices, key=test_iterator.class_indices.get)
    labels_path = model_path.with_suffix(".classes.json")
    if labels_path.exists():
        saved_labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if saved_labels != labels:
            raise ValueError("Test class order does not match the saved model labels.")
    model = load_model(model_path)
    if model.output_shape[-1] != len(labels):
        raise ValueError("Test class count does not match the model output.")
    
    test_loss, test_accuracy = model.evaluate(test_iterator)
    print(f"Test results: loss={test_loss:.4f}, accuracy={test_accuracy:.2%}")

    test_iterator.reset()
    predictions = model.predict(test_iterator)
    predicted = np.argmax(predictions, axis=1)
    matrix = tf.math.confusion_matrix(
        test_iterator.classes, predicted, num_classes=test_iterator.num_classes
    ).numpy()
    print("Classes:", labels)
    print("Confusion matrix (rows: actual, columns: predicted):\n", matrix)


def create_train_validation_iterators(train_dir: Path, validation_dir: Path):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        shear_range=0.2,
        zoom_range=0.2,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )
    validation_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
    )

    train_iterator = train_datagen.flow_from_directory(
        train_dir,
        target_size=image_size,
        color_mode=color_mode,
        class_mode=class_mode,
        batch_size=batch_size,
        seed=random_seed,
    )
    validation_iterator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=image_size,
        color_mode=color_mode,
        class_mode=class_mode,
        batch_size=batch_size,
        seed=random_seed,
        shuffle=False,
    )
    return train_iterator, validation_iterator


def build_model(input_shape: tuple[int, int, int], num_classes: int) -> Sequential:
    set_random_seed(random_seed)

    model = Sequential()

    model.add(Input(shape=input_shape))

    model.add(Conv2D(filters=32, kernel_size=3, padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=2, strides=2))
    model.add(Dropout(0.05))

    model.add(Conv2D(filters=64, kernel_size=3, padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=2, strides=2))
    model.add(Dropout(0.05))

    model.add(Conv2D(filters=128, kernel_size=3, padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=2, strides=2))
    model.add(Dropout(0.05))

    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dropout(0.3))

    model.add(Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_run_logger(run_note: str) -> tuple[Path, CSVLogger]:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = PROJECT_ROOT / "artifacts" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / RUN_NOTE_FILENAME).write_text(f"{run_note.strip()}\n", encoding="utf-8")
    return run_dir, CSVLogger(str(run_dir / "history.csv"))


def save_class_labels(train_iterator) -> None:
    """Store labels in the exact order used by the training iterator."""
    labels = sorted(train_iterator.class_indices, key=train_iterator.class_indices.get)
    model_path.with_suffix(".classes.json").write_text(
        json.dumps(labels, indent=2) + "\n", encoding="utf-8"
    )


def save_training_plots(history, run_dir: Path) -> None:
    """Save training and validation metrics for a completed run."""
    import matplotlib.pyplot as plt

    epochs = range(1, len(history.history["loss"]) + 1)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    for metric in ("accuracy", "loss"):
        plt.plot(epochs, history.history[metric], label=f"Training {metric}")
        plt.plot(epochs, history.history[f"val_{metric}"], label=f"Validation {metric}")
        plt.axvline(
            best_epoch, color="gray", linestyle="--",
            label=f"Best validation loss (epoch {best_epoch})",
        )
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.savefig(run_dir / f"{metric}.png")
        plt.close()


def train_and_select_model(
    model: Sequential, train_iterator, validation_iterator, run_note: str
) -> None:
    run_dir, csv_logger = create_run_logger(run_note)

    early_stopping = EarlyStopping(
        monitor="val_loss", patience=8, restore_best_weights=True
    )

    history = model.fit(
        train_iterator,
        epochs=no_of_epochs,
        validation_data=validation_iterator,
        callbacks=[early_stopping, csv_logger],
    )

    save_training_plots(history, run_dir)

    new_validation_loss, new_validation_accuracy = model.evaluate(
        validation_iterator, verbose=0
    )

    if model_path.exists():
        old_model = load_model(model_path)
        old_validation_loss, old_validation_accuracy = old_model.evaluate(
            validation_iterator, verbose=0
        )

        print(
            f"Saved model: validation loss={old_validation_loss:.4f}, "
            f"accuracy={old_validation_accuracy:.2%}"
        )
        print(
            f"New model: validation loss={new_validation_loss:.4f}, "
            f"accuracy={new_validation_accuracy:.2%}"
        )

        if new_validation_loss < old_validation_loss:
            print("New model is better on validation data. Saving...")
            with (run_dir / RUN_NOTE_FILENAME).open("a", encoding="utf-8") as file:
                file.write(
                    f"SAVED. Result: validation loss={new_validation_loss:.4f}, "
                    f"accuracy={new_validation_accuracy:.2%}"
                )
            model.save(model_path)
            save_class_labels(train_iterator)
        else:
            print("Saved model is better on validation data. Keeping it.")
            with (run_dir / RUN_NOTE_FILENAME).open("a", encoding="utf-8") as file:
                file.write(
                    f"NOT SAVED. Result: validation loss={new_validation_loss:.4f}, "
                    f"accuracy={new_validation_accuracy:.2%}"
                )
    else:
        print(
            f"Saving first model: validation loss={new_validation_loss:.4f}, "
            f"accuracy={new_validation_accuracy:.2%}"
        )
        with (run_dir / RUN_NOTE_FILENAME).open("a", encoding="utf-8") as file:
            file.write(
                f"SAVED. Result: validation loss={new_validation_loss:.4f}, "
                f"accuracy={new_validation_accuracy:.2%}"
            )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)
        save_class_labels(train_iterator)

    print(f"Per-epoch results saved to {run_dir / 'history.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train or evaluate the plant disease CNN."
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the saved model on the held-out test set; use once after tuning.",
    )
    parser.add_argument(
        "--run-note",
        help="Description of the training run (prompts if omitted).",
    )
    args = parser.parse_args()

    run_note = args.run_note
    if not args.evaluate_test and run_note is None:
        try:
            run_note = input("Describe what changed in this run: ")
        except EOFError:
            parser.error(
                "a run note is required in non-interactive mode; use --run-note"
            )

    split_dir = PROJECT_ROOT / "data" / "split" / "plant-disease-detection"
    # Prepare the copies once; reuse the same split for training and evaluation.
    if not split_dir.exists():
        dataset_path = download_dataset()
        prepare_dataset(
            dataset_path / "Dataset",
            split_dir,
        )
        # Delete originals only after every image has been copied successfully.
        shutil.rmtree(dataset_path / "Dataset")
    train_dir = split_dir / "train"
    validation_dir = split_dir / "validation"
    test_dir = split_dir / "test"

    if args.evaluate_test:
        evaluate_saved_model(test_dir)
        return

    train_iterator, validation_iterator = create_train_validation_iterators(
        train_dir, validation_dir
    )
    model = build_model(train_iterator.image_shape, train_iterator.num_classes)
    train_and_select_model(model, train_iterator, validation_iterator, run_note)


if __name__ == "__main__":
    main()
