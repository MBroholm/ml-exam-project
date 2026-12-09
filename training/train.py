from pathlib import Path

from keras import Input
from keras.callbacks import EarlyStopping
from keras.layers import Conv2D, Dense, Flatten, MaxPool2D
from keras.models import Sequential, load_model
from keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore[reportMissingImports]

from training.download import download_dataset
from training.split import create_test_split

PROJECT_ROOT = Path(__file__).parent.parent

random_seed = 42  # Reproducible test holdout and generator shuffling.
image_size = (160, 160)
no_of_filters = 10  # Number of filters in the convolutional layer of the CNN model.
color_mode = "rgb"  # Color mode of the images. Can be either "rgb" or "grayscale".
class_mode = "categorical"  # Class mode for the labels. Can be either "categorical", "binary", or "sparse".
batch_size = 32
no_of_epochs = 10  # Number of epochs for training the model.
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

train_generator = train_datagen.flow_from_directory(
    train_val_dir,
    target_size=image_size,
    color_mode=color_mode,
    class_mode=class_mode,
    batch_size=batch_size,
    subset="training",
    seed=random_seed,
)

validation_generator = validation_datagen.flow_from_directory(
    train_val_dir,
    target_size=image_size,
    color_mode=color_mode,
    class_mode=class_mode,
    batch_size=batch_size,
    subset="validation",
    seed=random_seed,
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=image_size,
    color_mode=color_mode,
    class_mode=class_mode,
    batch_size=batch_size,
    shuffle=False,
)
