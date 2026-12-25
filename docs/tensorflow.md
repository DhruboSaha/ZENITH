# TensorFlow / Keras reference

For installation and basic training examples, see the
[README](../README.md#usage).

## Execution and schedule state

The TensorFlow schedule uses tracked float64 optimizer variables and a bounded
ring buffer with a single-entry resource scatter. It works in eager mode,
under `tf.function`, and with `model.fit`, without Python deque operations or
per-step NumPy callbacks. Its initial LR, full window, sum, historical maximum,
step count and native moment buffers are saved with the optimizer.

## Saving and restoring

```python
import tensorflow as tf
import zenith.tensorflow  # Register the custom optimizers before loading.

model.save("checkpoint.keras")
restored = tf.keras.models.load_model("checkpoint.keras")
optimizer = restored.optimizer
```

`get_config()` / optimizer serialization constructs a fresh optimizer at the
initial LR; `.keras` saves or `tf.train.Checkpoint` restore the actual history.
Restore the same window size when using a raw TensorFlow checkpoint. The Keras
model format includes the constructor configuration automatically. PyTorch and
TensorFlow checkpoints are framework-specific.

## Supported training modes

Supported mode: TensorFlow-backed Keras 3, dense finite gradients, scalar LR,
and single-replica training. Nonfinite norms fail before updating parameters.
Sparse `IndexedSlices`, external LR schedules, automatic gradient accumulation
and multi-replica training are rejected. Manual accumulation (one optimizer
call per update), native clipping and loss scaling are supported. Norms are
measured after unscaling and before explicitly requested native clipping.
Use `jit_compile=False`; XLA compilation is not part of the validated interface.
