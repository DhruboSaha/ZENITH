# ZENITH

**Adaptive learning rates from gradient-norm history.**

PyTorch optimizers for **ZENITH: An Algorithm for Automated Learning Rate
Adaptation** (AAAI 2027). ZENITH is built into the optimizer: use the normal
PyTorch training loop without a separate learning-rate scheduler.

```python
from zenith import ZENITH_SGD, ZENITH_Adam, ZENITH_AdamW

optimizer = ZENITH_Adam(model.parameters())
```

## Installation

Requires Python 3.10+ and PyTorch 2.4+.

```bash
git clone https://github.com/DhruboSaha/ZENITH.git
cd ZENITH
python -m pip install .
```

For editable installation with the example notebooks:

```bash
python -m pip install -e '.[examples]'
```

The distribution is named `zenith-optim`; the Python import is `zenith`.
These commands install from this repository and do not assume a PyPI release.

## Usage

Choose an optimizer and train normally:

```python
import torch
from zenith import ZENITH_Adam

optimizer = ZENITH_Adam(model.parameters(), lr=0.001, window_size=5000)
criterion = torch.nn.CrossEntropyLoss()

for inputs, targets in train_loader:
    optimizer.zero_grad()
    loss = criterion(model(inputs), targets)
    loss.backward()
    optimizer.step()
```

The other variants have the same interface:

```python
from zenith import ZENITH_SGD, ZENITH_AdamW

# Choose one optimizer for your model.
optimizer = ZENITH_SGD(model.parameters(), lr=0.1, window_size=5000)
# optimizer = ZENITH_AdamW(model.parameters(), lr=0.001, window_size=5000)
```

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

The implementations preserve the reference norm computation
(`clip_grad_norm_(..., max_norm=float('inf')).item()`), running-sum arithmetic
and update order. Adam's moments and AdamW's decoupled decay are handled by
PyTorch; ZENITH uses raw gradient norms, not preconditioned updates.

Parameter groups keep their own initial LRs and share one global multiplier.
Only parameters owned by the optimizer contribute to the norm. Call `step()`
once per actual update when accumulating gradients; window size counts updates,
not examples or epochs.

### Logging

After `step()`, `optimizer.last_grad_norm` exposes the norm already computed,
and `optimizer.param_groups[0]['lr']` is the LR for the next update. Capture
that group LR **before** `step()` if you want to log the LR actually used.

### Checkpoints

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

### Supported execution modes

Use dense gradients and scalar Python learning rates. Fused and differentiable
optimizer modes and CUDA graph capture are unsupported. Adam/AdamW reject
`capturable=True` as well. With AMP, unscale gradients before the optimizer
step. Do not attach another LR scheduler or manually rewrite group LRs.
Adam's optional `decoupled_weight_decay=True` is available when supported by
the installed native PyTorch Adam; `ZENITH_AdamW` is the dedicated AdamW variant.

The window requires O(window_size) scalar storage and O(1) bookkeeping per
update. The norm reduction and scalar GPU synchronization remain part of the
implementation; no zero-overhead or speedup claim is made for this package.

## Examples

The notebooks [MNIST](examples/MNIST.ipynb) and [CIFAR-10](examples/CIFAR10.ipynb)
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

## Tests

```bash
python -m pip install -e '.[dev]'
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
