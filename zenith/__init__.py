"""ZENITH optimizers for PyTorch and TensorFlow/Keras.

Choose ``zenith.pytorch`` or ``zenith.tensorflow`` for framework-specific
imports. Top-level optimizer names retain the original PyTorch interface.
"""

from importlib import import_module

__all__ = ["ZENITH_SGD", "ZENITH_Adam", "ZENITH_AdamW"]
__version__ = "0.2.0"


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(import_module(".pytorch", __name__), name)
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise ModuleNotFoundError("Install the PyTorch extra: pip install 'zenith-optim[pytorch]'") from error
        raise
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
