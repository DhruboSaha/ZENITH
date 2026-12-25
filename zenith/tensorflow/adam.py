"""Native TensorFlow/Keras Adam with the ZENITH schedule."""
import tensorflow as tf

from ._adaptive import _ZenithAdaptive


@tf.keras.utils.register_keras_serializable(package="zenith")
class ZENITH_Adam(_ZenithAdaptive, tf.keras.optimizers.Adam):
    """Keras Adam using raw gradient norms to set the next step's LR.

    Defaults retain Keras beta_1=0.9, beta_2=0.999 and epsilon=1e-7.
    The window, running sum and historical maximum are tracked optimizer state.
    Native Keras updates, including its epsilon convention and optional weight
    decay, are retained; this is not a bitwise clone of PyTorch Adam.
    """

    def __init__(self, learning_rate=.001, beta_1=.9, beta_2=.999, epsilon=1e-7,
                 amsgrad=False, *, window_size=5000, name="ZENITH_Adam", **kwargs):
        super().__init__(learning_rate=learning_rate, beta_1=beta_1, beta_2=beta_2,
                         epsilon=epsilon, amsgrad=amsgrad, window_size=window_size,
                         name=name, **kwargs)
