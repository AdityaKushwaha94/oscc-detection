"""Dataset loaders and augmentation. Binary layout: <data_dir>/<split>/{normal,oscc}/*.jpg"""
import pathlib

import tensorflow as tf

IMG_SIZE = (224, 224)   # VGG16's native input size
BATCH = 32
SEED = 42
CLASSES = ("normal", "oscc")   # position = label: 0 = normal, 1 = oscc
DATA_DIR = "data/blocked"      # written by src/split.py; data/random holds the other protocol
EXTENSIONS = (".jpg", ".jpeg", ".png")


def load_image(path) -> tf.Tensor:
    """
    One image as float32 RGB in 0..255 at IMG_SIZE.

    Training, evaluation, prediction and Grad-CAM all decode through this one
    function, so a deployed model sees pixels prepared exactly as in training.
    The source slides are 2048x1536; antialiasing matters at a 9x downscale.
    """
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image = tf.image.resize(image, IMG_SIZE, method="bilinear", antialias=True)
    return tf.ensure_shape(image, IMG_SIZE + (3,))


def list_split(split: str, data_dir: str = DATA_DIR) -> tuple[list[str], list[int]]:
    """Sorted file paths and labels of one split."""
    paths: list[str] = []
    labels: list[int] = []
    for label, name in enumerate(CLASSES):
        folder = pathlib.Path(data_dir) / split / name
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} not found; run src/split.py or pass --data")
        files = sorted(str(path) for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)
        paths.extend(files)
        labels.extend([label] * len(files))
    if not paths:
        raise FileNotFoundError(f"no images under {pathlib.Path(data_dir) / split}")
    return paths, labels


def load_split(split: str, shuffle: bool = False, data_dir: str = DATA_DIR,
               seed: int = SEED) -> tf.data.Dataset:
    paths, labels = list_split(split, data_dir)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(lambda path, label: (load_image(path), tf.reshape(tf.cast(label, tf.float32), (1,))),
                num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache()   # decode once; every later epoch reads from memory
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def augmentation() -> tf.keras.Sequential:
    """Light augmentation only: histology slides lose meaning under heavy distortion."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ], name="augmentation")
