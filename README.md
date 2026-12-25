<h1 align="center">
  ZENITH: An Algorithm for Automatic Learning Rate Scheduling
</h1>

<h3 align="center">AAAI 2027</h3>
<h3 align="center">Dhrubo Saha</h3>

## Overview

ZENITH automatically adjusts the learning rate during training to achieve strong performance in less time. You do not need to manually design a learning-rate schedule using step decay, cosine annealing, or other methods. 

ZENITH is available for SGD, Adam, and AdamW in PyTorch and TensorFlow/Keras. Replace your standard optimizer with its ZENITH counterpart (e.g., ZENITH_SGD instead of SGD) and keep your usual training loop. No separate learning-rate scheduler is needed.

## Installation

Requires Python 3.10+. Choose PyTorch 2.4+ or TensorFlow 2.16+ with Keras 3.3+.
Each backend can be installed and used without the other.

```bash
git clone https://github.com/DhruboSaha/ZENITH.git
cd ZENITH
python -m pip install '.[pytorch]'
# For TensorFlow instead:
# python -m pip install '.[tensorflow]'
```

The distribution is named `zenith-optim`; the Python import is `zenith`.
These commands install from this repository and do not assume a PyPI release.

## Usage

Use `ZENITH_SGD` in place of SGD and keep your usual training loop.

### PyTorch

```python
import torch
from zenith import ZENITH_SGD

optimizer = ZENITH_SGD(model.parameters(), lr=0.1, window_size=5000)
criterion = torch.nn.CrossEntropyLoss()

for inputs, targets in train_loader:
    optimizer.zero_grad()
    loss = criterion(model(inputs), targets)
    loss.backward()
    optimizer.step()
```

The other variants have the same interface:

```python
from zenith import ZENITH_Adam, ZENITH_AdamW

# Choose one optimizer for your model.
optimizer = ZENITH_Adam(model.parameters(), lr=0.001, window_size=5000)
# optimizer = ZENITH_AdamW(model.parameters(), lr=0.001, window_size=5000)
```

PyTorch defaults:

| Optimizer | Default initial LR | Default weight decay | Native update rule |
| --- | --- | --- | --- |
| `ZENITH_SGD` | `0.1` | `0` | PyTorch SGD |
| `ZENITH_Adam` | `0.001` | `0` | PyTorch Adam |
| `ZENITH_AdamW` | `0.001` | `0.01` | PyTorch AdamW |

All variants default to `window_size=5000`. SGD's initial LR of `0.1` matches
the reference experiments; it differs from native SGD's default of `0.001`.
Adam and AdamW retain `betas=(0.9, 0.999)`, `eps=1e-8`, and `amsgrad=False`.
SGD retains zero momentum by default. Supported native settings such as
momentum, weight decay, AMSGrad and `foreach` can be passed normally.

### TensorFlow / Keras

```python
import tensorflow as tf
from zenith.tensorflow import ZENITH_SGD

optimizer = ZENITH_SGD(learning_rate=0.1, window_size=5000)
model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
    jit_compile=False,
)
model.fit(train_dataset, epochs=50)
```

The other variants use the same Keras interface:

```python
from zenith.tensorflow import ZENITH_Adam, ZENITH_AdamW

# Choose one optimizer for your model.
optimizer = ZENITH_Adam(learning_rate=0.001, window_size=5000)
# optimizer = ZENITH_AdamW(learning_rate=0.001, window_size=5000)
```

Custom `GradientTape` loops work with the normal `apply_gradients` interface.
The Keras parameter is `learning_rate`; PyTorch uses `lr`. These classes
inherit native Keras SGD, Adam and AdamW; native update rules are retained.
The `zenith.tensorflow` imports do not load or require PyTorch.

TensorFlow / Keras defaults:

| Optimizer | Default initial LR | Native default epsilon | Native default weight decay |
| --- | --- | --- | --- |
| `ZENITH_SGD` | `0.1` | — | `None` |
| `ZENITH_Adam` | `0.001` | `1e-7` | `None` |
| `ZENITH_AdamW` | `0.001` | `1e-7` | `0.004` |

All variants default to `window_size=5000`. SGD's initial LR of `0.1` matches
the reference experiments. Other defaults are native Keras defaults. Keras
and PyTorch differ in Adam epsilon conventions, SGD momentum semantics when
LR changes, and weight-decay handling. In particular, Keras's optional
`weight_decay` is decoupled. Same-named settings do not imply
bitwise-equivalent training across frameworks.

## How the schedule works

For each optimizer step:

1. Measure the global L2 norm of the available raw gradients.
2. Perform the native optimizer update with the current learning rate.
3. Update the bounded window and its running sum.
4. Once the window is full, update the historical maximum of its rolling mean
   and set the learning rate for the **next** step:

   ```text
   next_lr = initial_lr * rolling_mean / maximum_rolling_mean_so_far
   ```

The initial LR is unchanged until the window fills. If the historical maximum
is at most `1e-8`, the initial LR is retained. There is no patience, additional
smoothing, LR floor or finite-threshold gradient clipping. A later rise in the
rolling mean can raise the LR again, up to the group's initial LR.

The PyTorch implementation preserves the reference norm computation
(`clip_grad_norm_(..., max_norm=float('inf')).item()`), running-sum arithmetic
and update order. Adam's moments and AdamW's decoupled decay are handled by
PyTorch; ZENITH uses raw gradient norms, not preconditioned updates.

Parameter groups keep their own initial LRs and share one global multiplier.
Only parameters owned by the optimizer contribute to the norm. Call `step()`
once per actual update when accumulating gradients; window size counts updates,
not examples or epochs.

### PyTorch logging

After `step()`, `optimizer.last_grad_norm` exposes the norm already computed,
and `optimizer.param_groups[0]['lr']` is the LR for the next update. Capture
that group LR **before** `step()` if you want to log the LR actually used.

### PyTorch checkpoints

Use the ordinary optimizer state-dict interface:

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
}, "checkpoint.pt")

checkpoint = torch.load("checkpoint.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
```

Restore into the same ZENITH optimizer class and parameter-group layout.
Checkpoints preserve native optimizer buffers and the complete ZENITH window,
running sum, maximum and step count. The saved window size overrides the
constructor's window size. Full stochastic-training reproducibility also
requires restoring the surrounding model/data RNG state and training position.

### PyTorch execution modes

Use dense gradients and scalar Python learning rates. Fused and differentiable
optimizer modes and CUDA graph capture are unsupported. Adam/AdamW reject
`capturable=True` as well. With AMP, unscale gradients before the optimizer
step. Do not attach another LR scheduler or manually rewrite group LRs.
Adam's optional `decoupled_weight_decay=True` is available when supported by
the installed native PyTorch Adam; `ZENITH_AdamW` is the dedicated AdamW variant.

The window requires O(window_size) scalar storage and O(1) bookkeeping per
update. The norm reduction and scalar GPU synchronization remain part of the
implementation; no zero-overhead or speedup claim is made for this package.

## TensorFlow / Keras details

The TensorFlow schedule uses tracked float64 optimizer variables and a bounded
ring buffer with a single-entry resource scatter. It works in eager mode,
under `tf.function`, and with `model.fit`, without Python deque operations or
per-step NumPy callbacks. Its initial LR, full window, sum, historical maximum,
step count and native moment buffers are saved with the optimizer.

```python
model.save("checkpoint.keras")
# Import zenith.tensorflow to register the custom optimizer before loading.
restored = tf.keras.models.load_model("checkpoint.keras")
optimizer = restored.optimizer
```

`get_config()` / optimizer serialization constructs a fresh optimizer at the
initial LR; `.keras` saves or `tf.train.Checkpoint` restore the actual history.
Restore the same window size when using a raw TensorFlow checkpoint. The Keras
model format includes the constructor configuration automatically. PyTorch and
TensorFlow checkpoints are framework-specific.

Supported mode: TensorFlow-backed Keras 3, dense finite gradients, scalar LR,
and single-replica training. Nonfinite norms fail before updating parameters.
Sparse `IndexedSlices`, external LR schedules, automatic gradient accumulation
and multi-replica training are rejected. Manual accumulation (one optimizer
call per update), native clipping and loss scaling are supported. Norms are
measured after unscaling and before explicitly requested native clipping.
Use `jit_compile=False`; XLA compilation is not part of the validated interface.

## Examples

### Notebook setup

From the cloned repository, install the dependencies for your framework:

```bash
python -m pip install '.[pytorch,examples]'
# For TensorFlow instead:
# python -m pip install '.[tensorflow-examples]'
```

For an editable installation, add `-e` to the command. Changes to the local
optimizer code will then take effect without reinstalling.

### PyTorch notebooks

The PyTorch notebooks [MNIST](examples/MNIST.ipynb) and [CIFAR-10](examples/CIFAR10.ipynb)
show how to choose any of the three optimizers. They use a small demonstration
CNN, rather than the paper's benchmark architectures, and evaluate the official
test split each epoch. They are usage examples, not the full experimental suite.

The same helper is available as a script:

```bash
python examples/train.py --dataset mnist --optimizer sgd --epochs 15
python examples/train.py --dataset cifar10 --optimizer adam --epochs 15
python examples/train.py --dataset cifar10 --optimizer adamw --epochs 15
```

Select a device with `--device cpu` or `--device cuda:0`. Omitting `--lr` uses
the selected optimizer's default. CSV metrics and resumable optimizer/model
state are written to a new directory under `runs/`.

For a quick offline smoke test:

```bash
python examples/train.py --dataset cifar10 --optimizer adamw --epochs 1 \
    --fake-data --device cpu --batch-size 8 --num-workers 0 --window-size 2
```

With full data and batch size 128, the default 5,000-step window fills during
epoch 11 on MNIST and epoch 13 on CIFAR-10. A short constant-LR run alone does
not exercise adaptation. Synthetic-data smoke-test accuracy is not a benchmark.

### Original experiment architectures in TensorFlow

[MNIST TensorFlow](examples/MNIST_TensorFlow.ipynb) ports the supplied
CIFAR-style EfficientNetB0 and defaults to 50 epochs, seed 42.
[CIFAR-10 TensorFlow](examples/CIFAR10_TensorFlow.ipynb) ports VGG19 and defaults
to 150 epochs, seed 44. Both retain batch size 128 and window size 5,000,
and offer SGD, Adam and AdamW selections.

```bash
python examples/tensorflow_train.py --dataset mnist --optimizer sgd
python examples/tensorflow_train.py --dataset cifar10 --optimizer sgd
python examples/tensorflow_train.py --dataset cifar10 --optimizer adam
python examples/tensorflow_train.py --dataset cifar10 --optimizer adamw
```

The TensorFlow runner preserves the original 32×32 RGB MNIST preparation,
light affine augmentation, CIFAR-10 reflect crop/flip, normalization constants,
model layouts, explicit symmetric padding and BN retention/epsilon. Block
drop-connect is disabled to match the supplied EfficientNet's effective graph;
classifier dropout remains 0.2. Framework RNGs, resize interpolation and BN
running-variance conventions differ, so these are faithful ports rather than
bitwise training reproductions.

The runner explicitly uses epsilon=1e-8 for Adam/AdamW and weight_decay=0.01
for AdamW to match the previous runs' configured values. These overrides are
separate from the standalone TensorFlow classes' native defaults above.
`--data-root` can reuse an existing trusted torchvision MNIST/CIFAR-10 cache;
otherwise the official Keras loaders are used. Batch/epoch CSVs and `last.keras`
are saved each epoch. As in the original logs, `Validation` means the test split.
`--train-limit`, `--test-limit` and `--window-size` allow explicitly marked short
validation runs; leave dataset limits unset for full experiments.

## Tests

```bash
python -m pip install -e '.[pytorch,dev]'
python -m unittest discover -s tests -v
python -m build
```

Tests use an independent, unmodified training function extracted from the
author's reference notebooks. The fixture is included under `tests/`, so the
suite needs neither experiment notebooks nor datasets. It checks exact losses,
norms, LR trajectories, weights and native moment buffers, including 5,005
updates across the default window. Coverage also includes closures, parameter
groups, native optimizer options, and checkpoint resumption before, at and
after the window fills. CUDA checks run when a CUDA device is available.

GitHub Actions runs CPU checks on the minimum supported PyTorch and current
PyTorch versions, validates notebooks, and builds and imports the wheel.

For TensorFlow-only testing:

```bash
python -m pip install -e '.[tensorflow,dev]'
python -m unittest discover -s tests -p 'test_tensorflow*.py' -v
```

Tests compare native Keras optimizers plus an independent Python reference
controller in eager and graph modes, including 5,005 updates for all variants,
moment/AMSGrad/EMA state, loss scaling, invalid-gradient handling, Keras model
training, and exact deterministic checkpoint resumption. Offline model and data
pipeline tests exercise the original experiment architectures too. CI tests
TensorFlow 2.16.2 / Keras 3.3.3 and current TensorFlow/Keras in environments
without PyTorch. CUDA TensorFlow execution is not claimed by the CPU test suite.

## Citation

If you use ZENITH in your research, please cite:

```bibtex
@inproceedings{saha2027zenith,
  title     = {ZENITH: An Algorithm for Automated Learning Rate Adaptation},
  author    = {Saha, Dhrubo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

[MIT](LICENSE).
