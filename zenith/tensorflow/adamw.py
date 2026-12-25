"""Native TensorFlow/Keras AdamW with the ZENITH schedule."""
import tensorflow as tf

from ._adaptive import _ZenithAdaptive


@tf.keras.utils.register_keras_serializable(package="zenith")
class ZENITH_AdamW(_ZenithAdaptive, tf.keras.optimizers.AdamW):
    """Keras AdamW with ZENITH and native decoupled weight decay.

    Native Keras defaults are retained: epsilon=1e-7 and weight_decay=0.004.
    Pass weight_decay=0.01 explicitly to match the earlier PyTorch run setting.
    All scheduling and native moment state are included in Keras checkpoints.
    """

    def __init__(self, learning_rate=.001, weight_decay=.004, beta_1=.9, beta_2=.999,
                 epsilon=1e-7, amsgrad=False, *, window_size=5000,
                 name="ZENITH_AdamW", **kwargs):
        super().__init__(learning_rate=learning_rate, weight_decay=weight_decay,
                         beta_1=beta_1, beta_2=beta_2, epsilon=epsilon,
                         amsgrad=amsgrad, window_size=window_size, name=name, **kwargs)
