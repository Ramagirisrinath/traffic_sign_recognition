"""Grad-CAM utilities for explainable traffic sign predictions."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.models import Model


def get_last_conv_layer_name(model: Model) -> str:
    """Return the name of the final Conv2D layer in a model."""
    for layer in reversed(model.layers):
        if isinstance(layer, Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the model.")


def generate_gradcam(
    model: Model,
    img_array: np.ndarray,
    class_idx: int,
    last_conv_layer_name: str,
) -> np.ndarray:
    """Generate a Grad-CAM overlay image for a model prediction."""
    try:
        import cv2

        grad_model = Model(
            inputs=model.inputs,
            outputs=[
                model.get_layer(last_conv_layer_name).output,
                model.output,
            ],
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            class_score = predictions[:, class_idx]

        gradients = tape.gradient(class_score, conv_outputs)
        pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        max_value = tf.reduce_max(heatmap)
        heatmap = heatmap / (max_value + tf.keras.backend.epsilon())
        heatmap = heatmap.numpy()

        heatmap = cv2.resize(heatmap, (64, 64))
        heatmap_uint8 = np.uint8(255 * heatmap)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

        original = np.squeeze(img_array, axis=0)
        original_uint8 = np.uint8(np.clip(original * 255, 0, 255))
        superimposed = cv2.addWeighted(original_uint8, 0.5, colored_heatmap, 0.5, 0)
        return superimposed.astype(np.uint8)
    except Exception:
        original = np.squeeze(img_array, axis=0)
        if original.max() <= 1.0:
            original = original * 255
        return np.uint8(np.clip(original, 0, 255))
