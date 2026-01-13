import os
from typing import List, Tuple

import numpy as np
import tensorflow as tf
import keras


CLASS_NAMES: List[str] = ["CNV", "DME", "DRUSEN", "NORMAL"]


# Patch keras.layers.Dense to ignore the extra "quantization_config" argument
_Dense = keras.layers.Dense
_dense_init = _Dense.__init__


def _patched_dense_init(self, *args, quantization_config=None, **kwargs): 
    _dense_init(self, *args, **kwargs)


_Dense.__init__ = _patched_dense_init


class OCTPredictor:
    """Thin wrapper around the trained Keras model for OCT classification."""

    def __init__(self, model_path: str = "Trained_Model.keras") -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        
        self.model = tf.keras.models.load_model(model_path, compile=False, safe_mode=False)

    def predict_proba(self, image_path: str) -> np.ndarray:
        """Return per-class probabilities for a single OCT image path."""

        img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
        x = tf.keras.utils.img_to_array(img)
        x = np.expand_dims(x, axis=0)

        preds = self.model.predict(x)
        return preds[0]

    def predict(self, image_path: str) -> Tuple[str, float, np.ndarray]:
        """Return label, confidence, and full probability vector for an image."""

        probabilities = self.predict_proba(image_path)
        index = int(np.argmax(probabilities))
        label = CLASS_NAMES[index]
        confidence = float(probabilities[index])
        return label, confidence, probabilities
