# 📓 Example notebooks

This guide covers notebook setup and dataset downloads. Run the setup commands from the repository root (`ZENITH/`).

[Back to the main README](../README.md).

## 🛠️ Notebook setup

Clone the repository and create a Python environment from its root:

```bash
git clone https://github.com/DhruboSaha/ZENITH.git
cd ZENITH
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with `.venv\Scripts\Activate.ps1`.
Install the example dependencies for the framework you want to use:

```bash
python -m pip install '.[pytorch,examples]'
# For TensorFlow instead:
# python -m pip install '.[tensorflow-examples]'
```

These extras include the framework, JupyterLab, plotting tools, and dataset
download tools. Register the environment and open JupyterLab:

```bash
python -m ipykernel install --user --name zenith-examples --display-name "ZENITH examples"
python -m jupyterlab
```

Open a notebook under `examples/`, select the **ZENITH examples** kernel, and run
the cells from top to bottom. In VS Code, use the Jupyter extension and select
the same `.venv` environment. Every notebook includes its model and training code.

The defaults use the saved full-run configuration. For a quick setup check,
set `EPOCHS = 1`; reduce `BATCH_SIZE` for a GPU with less memory. PyTorch notebooks
use zero data workers on Windows and macOS to support notebook execution there.
GPU support depends on your framework installation and GPU driver; consult the
[PyTorch installation guide](https://pytorch.org/get-started/locally/) or
[TensorFlow GPU installation guide](https://www.tensorflow.org/install/pip)
if the notebook's device line shows CPU. Each run saves CSV metrics, figures,
and a model/optimizer checkpoint to a new directory under `runs/`.

## 🗂️ Dataset downloads

The first data cell downloads missing data and reuses it on later runs:

| Dataset | Source and preparation |
| --- | --- |
| MNIST, CIFAR-10, CIFAR-100 | Downloaded by the framework's dataset loader. |
| Food-101 | Downloaded and extracted automatically from [ETH Zurich](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/); the archive is about 5 GB. |
| Tiny ImageNet | Downloaded and extracted automatically from [Stanford](https://cs231n.stanford.edu/tiny-imagenet-200.zip); about 248 MB to download, with 2 GB free space recommended. |
| ImageNet-100 | Downloaded automatically from the [public Kaggle dataset, version 8](https://www.kaggle.com/datasets/ambityga/imagenet100/versions/8), with a [Google Drive backup](https://drive.google.com/file/d/1zzb7PkhB1uHkBCH624NvKkzP2VxUFjWb/view); about 17.3 GB to download, with 40 GB free space recommended. |

Tiny ImageNet and ImageNet-100 downloads show progress, resume when a cell is
rerun after interruption, and verify the archive's SHA-256 before extraction.
The public Kaggle source gives ImageNet-100 an alternative to the Drive copy.
If automated downloads are temporarily unavailable, use either source's browser
download and save the ZIP as `data/ImageNet100.zip` or `data/tiny-imagenet-200.zip`,
then rerun the data cell. The notebook errors include the expected local path.

For existing ImageNet data, set `DATASET_DIR` in either ImageNet-100 notebook.
The loader supports `train/val` and `train.X*/val.X` directories. The same 100
class IDs are included in both notebooks; the loader selects those classes
from an organized full-ImageNet directory too. It checks for 130,000 training
images and 5,000 validation images with matching class labels. Changing
`DATA_DIR` lets you keep large datasets on another drive.

## TensorFlow / Keras notes

Custom `GradientTape` loops work with the normal `apply_gradients` interface.
The Keras parameter is `learning_rate`; PyTorch uses `lr`. These classes
inherit native Keras SGD, Adam and AdamW; native update rules are retained.
The `zenith.tensorflow` imports do not load or require PyTorch.
