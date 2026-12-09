from pathlib import Path

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from training.download import download_dataset

PROJECT_ROOT = Path(__file__).parent.parent

dataset_path = download_dataset()

target_size = (
    160  # Pixel dimension of the images after ImageDataGenerator preprocessing.
)
no_of_filters = 10  # Number of filters in the convolutional layer of the CNN model.
color_mode = "rgb"  # Color mode of the images. Can be either "rgb" or "grayscale".
class_mode = "categorical"  # Class mode for the labels. Can be either "categorical", "binary", or "sparse".
no_of_epochs = 10  # Number of epochs for training the model.

model_path = PROJECT_ROOT / "artifacts" / "models" / "trashnet_model.keras"  # Path to save the trained model.

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
)

