from pathlib import Path

from keras import Input
from keras.callbacks import EarlyStopping
from keras.layers import Conv2D, Dense, Dropout, GlobalAveragePooling2D, MaxPool2D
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
)  # Path to save the trained model.

dataset_path = download_dataset()
train_val_dir, test_dir = create_test_split(
    dataset_path, PROJECT_ROOT / "data" / "splits", seed=random_seed
)

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=validation_split,
)

validation_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=validation_split,
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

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
)

test_iterator = test_datagen.flow_from_directory(
    test_dir,
    target_size=image_size,
    color_mode=color_mode,
    class_mode=class_mode,
    batch_size=batch_size,
    shuffle=False,
)

set_random_seed(random_seed)
model = Sequential()

model.add(Input(shape=train_iterator.image_shape))

model.add(Conv2D(32, kernel_size=3, padding="same", activation="relu"))
model.add(MaxPool2D(pool_size=2, strides=2))

model.add(Conv2D(64, kernel_size=3, padding="same", activation="relu"))
model.add(MaxPool2D(pool_size=2, strides=2))

model.add(Conv2D(128, kernel_size=3, padding="same", activation="relu"))
model.add(MaxPool2D(pool_size=2, strides=2))

model.add(GlobalAveragePooling2D())
model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))
model.add(Dense(train_iterator.num_classes, activation="softmax"))

adam = Adam(learning_rate=0.001)
model.compile(optimizer=adam, loss="categorical_crossentropy", metrics=["accuracy"])

early_stopping = EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)  # stop training if validation loss does not improve for 5 epochs

model.fit(
    train_iterator,
    epochs=no_of_epochs,
    validation_data=validation_iterator,
    callbacks=[early_stopping],
)

new_loss, new_accuracy = model.evaluate(test_iterator)

if model_path.exists():
    old_model = load_model(model_path)
    old_loss, old_accuracy = old_model.evaluate(test_iterator)

    print(f"Old model: loss={old_loss:.4f}, accuracy={old_accuracy:.2%}")
    print(f"New model: loss={new_loss:.4f}, accuracy={new_accuracy:.2%}")

    if new_loss < old_loss:
        print("New model is better. Saving...")
        model.save(model_path)
    else:
        print("Old model is better. Keeping it.")
else:
    print("No previous model found. Saving new model...")
    model.save(model_path)