"""TensorFlow/Keras SGD with the ZENITH gradient-history schedule."""

import tensorflow as tf

from ._adaptive import _ZenithAdaptive


@tf.keras.utils.register_keras_serializable(package="zenith")
class ZENITH_SGD(_ZenithAdaptive, tf.keras.optimizers.SGD):
    """Native Keras SGD, updating the ZENITH LR after each parameter update.

    ``learning_rate=0.1`` matches the reference experiment; other defaults are
    native Keras SGD defaults. The 5,000-entry history uses tracked float64
    optimizer variables and an O(1) ring-buffer update, so eager execution,
    tf.function and Keras checkpoints use the same scheduling logic.

    Use dense, finite gradients and a scalar LR. Sparse gradients, external LR
    schedules, automatic gradient accumulation and multi-replica training are
    unsupported. Manual accumulation and native loss scaling are supported.
    Native clipping, if explicitly requested, happens AFTER norm measurement.
    """

    def __init__(self, learning_rate=0.1, momentum=0.0, nesterov=False, *,
                 window_size=5000, name="ZENITH_SGD", **kwargs):
        super().__init__(learning_rate=learning_rate, momentum=momentum,
                         nesterov=nesterov, window_size=window_size, name=name, **kwargs)
