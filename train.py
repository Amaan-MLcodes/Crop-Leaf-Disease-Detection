import gc
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

DATA_DIR = Path("dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Tuned for faster runs and lower peak memory on 8 GB RAM
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
INITIAL_EPOCHS = 3
FINE_TUNE_EPOCHS = 2
PREFETCH_BUFFER = 2
FINE_TUNE_AT = -20  # Unfreeze only top 20 backbone layers


def load_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_ds.class_names
    with open(MODEL_DIR / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    return (
        train_ds.prefetch(buffer_size=PREFETCH_BUFFER),
        val_ds.prefetch(buffer_size=PREFETCH_BUFFER),
        class_names,
    )


def build_model(num_classes: int):
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.1),
    ])

    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def main():
    train_ds, val_ds, class_names = load_datasets()
    print(f"Loaded {len(class_names)} classes.")

    model, base_model = build_model(len(class_names))

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "crop_disease_mobilenetv2.keras"),
        save_best_only=True,
        monitor="val_accuracy",
        mode="max",
    )
    early_stop_cb = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )

    print("\n--- Phase 1: Training Classifier Head ---")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        callbacks=[checkpoint_cb, early_stop_cb],
    )

    print("\n--- Phase 2: Fine-Tuning Top Backbone Layers ---")
    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    # Keep BatchNorm layers frozen during fine-tuning for stability and lower overhead
    for layer in base_model.layers[FINE_TUNE_AT:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=[checkpoint_cb, early_stop_cb],
    )

    gc.collect()
    print(f"\nDone! Saved model to {MODEL_DIR / 'crop_disease_mobilenetv2.keras'}")


if __name__ == "__main__":
    main()