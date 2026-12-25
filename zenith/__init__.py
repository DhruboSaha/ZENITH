"""ZENITH optimizers. TensorFlow is available through ``zenith.tensorflow``."""

from importlib import import_module

__all__ = ["ZENITH_SGD", "ZENITH_Adam", "ZENITH_AdamW"]
__version__ = "0.2.0"


def __getattr__(name):
    modules = {"ZENITH_SGD": "sgd", "ZENITH_Adam": "adam", "ZENITH_AdamW": "adamw"}
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(import_module(f".{modules[name]}", __name__), name)
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise ModuleNotFoundError("Install the PyTorch extra: pip install 'zenith-optim[pytorch]'") from error
        raise
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
