import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from PIL import Image

print("Loading EMNIST ByClass dataset...")

ds_train, ds_test = tfds.load(
    "emnist/byclass",
    split=["train", "test"],
    as_supervised=True
)

def extract_uppercase(ds, resize_to=(64, 64)):

    images = []
    labels = []

    for img, label in tfds.as_numpy(ds):

        lbl = int(label)

        # Uppercase A-Z only
        if 10 <= lbl <= 35:

            image = img[:, :, 0]

            image = np.transpose(image)
            image = np.fliplr(image)

            image = Image.fromarray(
                image.astype("uint8")
            ).resize(
                resize_to
            )

            images.append(
                np.array(
                    image,
                    dtype="float32"
                ) / 255.0
            )

            labels.append(
                lbl - 10
            )

    return (
        np.array(images, dtype="float32"),
        np.array(labels, dtype="int64")
    )

print("Filtering uppercase letters (A-Z)...")

x_train, y_train = extract_uppercase(ds_train)
x_test, y_test = extract_uppercase(ds_test)

indices = np.arange(len(x_train))
np.random.shuffle(indices)

x_train = x_train[indices]
y_train = y_train[indices]

print("Training images:", len(x_train))
print("Testing images:", len(x_test))

print("Building CNN...")

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(64, 64)
    ),

    tf.keras.layers.Reshape(
        (64, 64, 1)
    ),

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),

    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),

    tf.keras.layers.Conv2D(
        256,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        512,
        activation="relu"
    ),

    tf.keras.layers.Dropout(
        0.4
    ),

    tf.keras.layers.Dense(
        26,
        activation="softmax"
    )

])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training...")

model.fit(
    x_train,
    y_train,
    epochs=15,
    batch_size=128,
    validation_data=(x_test, y_test)
)

loss, accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print(
    f"\nTest Accuracy: {accuracy*100:.2f}%"
)

print(x_train.shape)
print(model.input_shape)

model.save(
    "uppercase_letters_model.keras"
)

print(
    "Model saved as uppercase_letters_model.keras"
)
