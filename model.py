"""
model.py
--------
Defines the deep neural network architecture used for cyberattack
(network intrusion) detection.
"""

from tensorflow import keras
from tensorflow.keras import layers


def build_dnn_model(input_dim: int, num_classes: int = 2) -> keras.Model:
    """
    Build a fully-connected deep neural network for intrusion detection.

    Parameters
    ----------
    input_dim : int
        Number of input features (41 for NSL-KDD).
    num_classes : int
        2 for binary (normal vs attack), 5 for multiclass
        (normal, dos, probe, r2l, u2r).

    Returns
    -------
    A compiled keras.Model
    """
    inputs = keras.Input(shape=(input_dim,), name="features")

    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
        loss = "sparse_categorical_crossentropy"

    model = keras.Model(inputs=inputs, outputs=outputs, name="cyberattack_detector")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss,
        metrics=["accuracy"],
    )
    return model
