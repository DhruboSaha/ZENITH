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

ZENITH is available for SGD, Adam, and AdamW in PyTorch and TensorFlow/Keras. Replace your standard optimizer with its ZENITH counterpart (e.g., ZENITH_SGD instead of SGD) and keep your usual training loop. No separate learning-rate scheduler is needed.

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

These two notebooks train **VGG19 on CIFAR-10 with ZENITH_SGD for 200 epochs**.
They include saved outputs and separate plots of gradient norm, learning rate,
loss, and accuracy. You can read the results immediately or run the cells one
at a time to train the model yourself.

| Framework | Notebook |
| --- | --- |
| PyTorch | [CIFAR-10 with ZENITH SGD](examples/CIFAR10_PyTorch.ipynb) |
| TensorFlow / Keras | [CIFAR-10 with ZENITH SGD](examples/CIFAR10_TensorFlow.ipynb) |

Both use an initial LR of `0.1`, a window size of `5000`, batch size `128`,
and seed `44`. The model, data preparation, optimizer, and training loop are
defined in the notebook. All 50,000 training images are used, and the official
10,000-image test set is evaluated after each epoch.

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
cells from top to bottom. A GPU is recommended for the full 200-epoch run.
Each run saves CSV metrics, figures, and a model/optimizer checkpoint to a
new directory under `runs/`.

## 📝 Citation

If you use ZENITH in your research, please cite:

```bibtex
@inproceedings{saha2027zenith,
  title     = {ZENITH: An Algorithm for Automated Learning Rate Adaptation},
  author    = {Saha, Dhrubo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## ⚖️ License

[MIT](LICENSE).
