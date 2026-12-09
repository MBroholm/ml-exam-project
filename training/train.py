import argparse
from datetime import datetime
from pathlib import Path

from keras import Input
from keras.callbacks import CSVLogger, EarlyStopping
from keras.layers import Conv2D, Dense, Dropout, Flatten, MaxPool2D
from keras.models import Sequential, load_model
from keras.optimizers import Adam
from keras.utils import set_random_seed
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore[reportMissingImports]

from training.download import download_dataset
from training.split import create_test_split

PROJECT_ROOT = Path(__file__).parent.parent

random_seed = 42  # Reproducible test holdout and generator shuffling.
image_size = (160, 160)
color_mode = "rgb"  # Color mode of the images. Can be either "rgb" or "grayscale".
class_mode = "categorical"  # Class mode for the labels. Can be either "categorical", "binary", or "sparse".
batch_size = 32
no_of_epochs = 30  # Number of epochs for training the model.
validation_split = 0.15 / 0.85  # Reserve 15% of the full dataset for validation.

model_path = (
    PROJECT_ROOT / "artifacts" / "models" / "trashnet_model.keras"
)  # Path to save the best validation model.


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
    model = load_model(model_path)
    test_loss, test_accuracy = model.evaluate(test_iterator)
    print(f"Test results: loss={test_loss:.4f}, accuracy={test_accuracy:.2%}")


def create_train_validation_iterators(train_val_dir: Path):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        shear_range=0.2,
        zoom_range=0.2,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        validation_split=validation_split,
    )
    validation_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=validation_split,
    )

    train_iterator = train_datagen.flow_from_directory(
        train_val_dir,
        target_size=image_size,
        color_mode=color_mode,
        class_mode=class_mode,
        batch_size=batch_size,
        subset="training",
        seed=random_seed,
    )
    validation_iterator = validation_datagen.flow_from_directory(
        train_val_dir,
        target_size=image_size,
        color_mode=color_mode,
        class_mode=class_mode,
        batch_size=batch_size,
        subset="validation",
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

    model.add(Conv2D(filters=64, kernel_size=3, padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=2, strides=2))

    model.add(Conv2D(filters=128, kernel_size=3, padding="same", activation="relu"))
    model.add(MaxPool2D(pool_size=2, strides=2))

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


def create_run_logger() -> tuple[Path, CSVLogger]:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = PROJECT_ROOT / "artifacts" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    run_note = input("Describe what changed in this run: ")
    (run_dir / "run-note.txt").write_text(f"{run_note.strip()}\n", encoding="utf-8")
    return run_dir, CSVLogger(str(run_dir / "history.csv"))


def train_and_select_model(
    model: Sequential, train_iterator, validation_iterator
) -> None:
    run_dir, csv_logger = create_run_logger()

    early_stopping = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    model.fit(
        train_iterator,
        epochs=no_of_epochs,
        validation_data=validation_iterator,
        callbacks=[early_stopping, csv_logger],
    )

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
            model.save(model_path)
        else:
            print("Saved model is better on validation data. Keeping it.")
    else:
        print(
            f"Saving first model: validation loss={new_validation_loss:.4f}, "
            f"accuracy={new_validation_accuracy:.2%}"
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)

    print(f"Per-epoch results saved to {run_dir / 'history.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate the TrashNet CNN.")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the saved model on the held-out test set; use once after tuning.",
    )
    args = parser.parse_args()

    dataset_path = download_dataset()
    train_val_dir, test_dir = create_test_split(
        dataset_path, PROJECT_ROOT / "data" / "splits", seed=random_seed
    )

    if args.evaluate_test:
        evaluate_saved_model(test_dir)
        return

    train_iterator, validation_iterator = create_train_validation_iterators(
        train_val_dir
    )
    model = build_model(train_iterator.image_shape, train_iterator.num_classes)
    train_and_select_model(model, train_iterator, validation_iterator)


if __name__ == "__main__":
    main()
