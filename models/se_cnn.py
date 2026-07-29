"""Squeeze-and-Excitation CNN architecture for traffic sign recognition."""

from __future__ import annotations

from tensorflow.keras import Model, regularizers
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
    Multiply,
    ReLU,
    Reshape,
)
from tensorflow.keras.optimizers import Adam


def se_block(inputs, ratio: int = 16, name: str | None = None):
    """Apply a Squeeze-and-Excitation attention block to a feature tensor."""
    channels = int(inputs.shape[-1])
    reduced_channels = max(channels // ratio, 1)
    prefix = name or "se"

    squeeze = GlobalAveragePooling2D(name=f"{prefix}_squeeze")(inputs)
    excitation = Dense(
        reduced_channels,
        activation="relu",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{prefix}_se_reduce",
    )(squeeze)
    excitation = Dense(
        channels,
        activation="sigmoid",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(1e-4),
        name=f"{prefix}_se_expand",
    )(excitation)
    excitation = Reshape((1, 1, channels), name=f"{prefix}_se_reshape")(excitation)

    return Multiply(name=f"{prefix}_se_scale")([inputs, excitation])


def _conv_attention_block(inputs, filters: int, block_name: str):
    """Build one Conv-BN-ReLU-SE-MaxPool block."""
    x = Conv2D(
        filters,
        (3, 3),
        padding="same",
        kernel_initializer="he_normal",
        name=f"{block_name}_conv",
    )(inputs)
    x = BatchNormalization(name=f"{block_name}_bn")(x)
    x = ReLU(name=f"{block_name}_relu")(x)
    x = se_block(x, name=block_name)
    x = MaxPooling2D((2, 2), name=f"{block_name}_pool")(x)
    return x


def build_se_cnn(num_classes: int, input_shape: tuple[int, int, int] = (64, 64, 3)) -> Model:
    """Build and compile an SE-CNN model using the Keras Functional API."""
    inputs = Input(shape=input_shape, name="traffic_sign_input")

    x = _conv_attention_block(inputs, 32, "block1")
    x = _conv_attention_block(x, 64, "block2")
    x = _conv_attention_block(x, 128, "block3")
    x = Dropout(0.4, name="feature_dropout")(x)
    x = Flatten(name="flatten")(x)
    x = Dense(
        256,
        activation="relu",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(1e-4),
        name="classifier_dense",
    )(x)
    x = Dropout(0.3, name="classifier_dropout")(x)
    outputs = Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=regularizers.l2(1e-4),
        name="predictions",
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name="SE_CNN_Traffic_Sign_Recognizer")
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    demo_model = build_se_cnn(num_classes=8)
    demo_model.summary()
