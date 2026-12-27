<h1 align="center">
  ZENITH: An Algorithm for Automatic Learning Rate Scheduling
</h1>

<h3 align="center">AAAI 2027</h3>
<h3 align="center">Dhrubo Saha</h3>

<p align="center">
  <a href="https://arxiv.org/abs/2601.15212">
    <img src="https://img.shields.io/badge/arXiv-2601.15212-b31b1b" alt="arXiv: 2601.15212">
  </a>
</p>

## 📖 Overview

ZENITH automatically adjusts the learning rate during training to achieve strong performance in less time. You do not need to manually design a learning-rate schedule using step decay, cosine annealing, or other methods. 

ZENITH is available for SGD, Adam, and AdamW in PyTorch and TensorFlow/Keras. Replace your standard optimizer with its ZENITH counterpart (e.g., ZENITH_SGD instead of SGD) and keep your usual training loop. If you use ZENITH, you do not need a separate learning rate schedule because ZENITH will take care of it automatically.

## 📦 Installation

Requires Python 3.10+. Choose PyTorch 2.4+ or TensorFlow 2.16+ with Keras 3.3+.
Each backend can be installed and used without the other.
Use `zenith.pytorch` for PyTorch and `zenith.tensorflow` for TensorFlow/Keras.

```bash
git clone https://github.com/DhruboSaha/ZENITH.git
cd ZENITH
python -m pip install '.[pytorch]'
# For TensorFlow instead:
# python -m pip install '.[tensorflow]'
```

The distribution is named `zenith-optim`; the Python import is `zenith`.
These commands install from this repository and do not assume a PyPI release.

## 🚀 Usage

Use `ZENITH_SGD` in place of SGD and keep your usual training loop. You still need to set the initial learning rate as usual.

### 🔥 PyTorch

```python
import torch
from zenith.pytorch import ZENITH_SGD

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
from zenith.pytorch import ZENITH_Adam, ZENITH_AdamW

# Choose one optimizer for your model.
optimizer = ZENITH_Adam(model.parameters(), lr=0.001, window_size=5000)
# optimizer = ZENITH_AdamW(model.parameters(), lr=0.001, window_size=5000)
```


### 🧠 TensorFlow / Keras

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

## 📓 Examples

These notebooks train the reference models from scratch with **ZENITH_SGD**.
They include saved outputs and separate plots of gradient norm, learning rate,
loss, and accuracy. You can read the results or run the cells one at a time.

| Dataset | Model | PyTorch | TensorFlow / Keras |
| --- | --- | --- | --- |
| MNIST | EfficientNetB0 | [Notebook](examples/MNIST_PyTorch.ipynb) | [Notebook](examples/MNIST_TensorFlow.ipynb) |
| CIFAR-10 | VGG19 | [Notebook](examples/CIFAR10_PyTorch.ipynb) | [Notebook](examples/CIFAR10_TensorFlow.ipynb) |
| CIFAR-100 | ResNet50 | [Notebook](examples/CIFAR100_PyTorch.ipynb) | [Notebook](examples/CIFAR100_TensorFlow.ipynb) |
| Food-101 | DLA | [Notebook](examples/Food101_PyTorch.ipynb) | [Notebook](examples/Food101_TensorFlow.ipynb) |
| Tiny ImageNet | GoogLeNet (Inception) | [Notebook](examples/TinyImageNet_PyTorch.ipynb) | [Notebook](examples/TinyImageNet_TensorFlow.ipynb) |
| ImageNet-100 | DenseNet121 | [Notebook](examples/ImageNet100_PyTorch.ipynb) | [Notebook](examples/ImageNet100_TensorFlow.ipynb) |

All examples use an initial LR of `0.1`, a window size of `5000`, and batch
size `128`, with the remaining SGD parameters at their defaults. CIFAR-10 uses
seed `44`; MNIST, CIFAR-100, Food-101, Tiny ImageNet, and ImageNet-100 use seed `42`,
following their reference experiments. Each notebook defines its model, data
preparation, optimizer, and training loop. Training uses the full official
training split, and the full labeled evaluation split is evaluated after each
epoch: the validation split for Tiny ImageNet and ImageNet-100, and the test
split for the other datasets.

### 🛠️ Notebook setup

From the cloned repository, install the dependencies for your framework:

```bash
python -m pip install '.[pytorch,examples]'
# For TensorFlow instead:
# python -m pip install '.[tensorflow-examples]'
```

For an editable installation, add `-e` to the command. Changes to the local
optimizer code will then take effect without reinstalling.

Select the installed Python environment as the Jupyter kernel, then run the
cells from top to bottom. A GPU is recommended for the full training runs.
Each run saves CSV metrics, figures, and a model/optimizer checkpoint to a
new directory under `runs/`.

For ImageNet-100, place your `ImageNet100.zip` in `data/` or set `DATASET_DIR`
to an extracted directory in the notebook. The reference uses 100 classes,
130,000 training images, and 5,000 validation images.

## 📝 Citation

If you use ZENITH in your research, please cite the [paper](https://arxiv.org/abs/2601.15212):

```bibtex
@misc{saha2026zenith,
  title         = {{ZENITH}: Automated Gradient Norm Informed Stochastic Optimization},
  author        = {Saha, Dhrubo},
  year          = {2026},
  eprint        = {2601.15212},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2601.15212},
  url           = {https://arxiv.org/abs/2601.15212}
}
```

## ⚖️ License

[MIT](LICENSE).
