"""Small MNIST/CIFAR-10 usage examples for the ZENITH optimizers.

These use a small demonstration CNN, not the paper's benchmark architectures.
Run from an installed checkout; --fake-data exercises the code without downloads.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from zenith import ZENITH_SGD, ZENITH_Adam, ZENITH_AdamW

OPTIMIZERS = {"sgd": ZENITH_SGD, "adam": ZENITH_Adam, "adamw": ZENITH_AdamW}


class SmallCNN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, inputs):
        return self.classifier(self.features(inputs).flatten(1))


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loaders(dataset, data_root, batch_size=128, num_workers=2, fake_data=False):
    if dataset == "mnist":
        shape = (1, 28, 28)
        transform_train = transform_test = transforms.Compose([
            transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,)),
        ])
        dataset_class = datasets.MNIST
    elif dataset == "cifar10":
        shape = (3, 32, 32)
        normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize,
        ])
        transform_test = transforms.Compose([transforms.ToTensor(), normalize])
        dataset_class = datasets.CIFAR10
    else:
        raise ValueError("dataset must be mnist or cifar10")
    if fake_data:
        training = datasets.FakeData(size=32, image_size=shape, num_classes=10, transform=transform_train)
        testing = datasets.FakeData(size=16, image_size=shape, num_classes=10, transform=transform_test, random_offset=32)
    else:
        training = dataset_class(str(data_root), train=True, download=True, transform=transform_train)
        testing = dataset_class(str(data_root), train=False, download=True, transform=transform_test)
    return (DataLoader(training, batch_size=batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(testing, batch_size=batch_size, shuffle=False, num_workers=num_workers))


def train(model, train_loader, test_loader, optimizer, device, epochs, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    criterion = nn.CrossEntropyLoss()
    history = []
    with (output_dir / "epochs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "test_accuracy", "next_lr"])
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss, total = 0., 0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                loss = criterion(model(inputs), targets)
                loss.backward()
                optimizer.step()  # All ZENITH logic is inside the optimizer.
                total_loss += loss.item() * targets.size(0)
                total += targets.size(0)
            model.eval()
            correct, tested = 0, 0
            with torch.no_grad():
                for inputs, targets in test_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    correct += model(inputs).argmax(1).eq(targets).sum().item()
                    tested += targets.size(0)
            row = dict(epoch=epoch, train_loss=total_loss / total,
                       test_accuracy=100. * correct / tested, next_lr=optimizer.param_groups[0]["lr"])
            history.append(row); writer.writerow(row); f.flush()
            print(f"Epoch {epoch}/{epochs} | loss={row['train_loss']:.5f} | "
                  f"test={row['test_accuracy']:.2f}% | next LR={row['next_lr']:.6g}", flush=True)
            temporary = output_dir / "last.tmp"
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict()}, temporary)
            temporary.replace(output_dir / "last.pt")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    parser.add_argument("--optimizer", choices=list(OPTIMIZERS), default="sgd")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-size", type=int, default=5000)
    parser.add_argument("--lr", type=float, help="Omit to use the selected optimizer's default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fake-data", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs/batch-size must be positive and num-workers nonnegative")
    set_seed(args.seed)
    device = torch.device(args.device)
    train_loader, test_loader = make_loaders(args.dataset, args.data_root, args.batch_size, args.num_workers, args.fake_data)
    model = SmallCNN(1 if args.dataset == "mnist" else 3).to(device)
    options = dict(window_size=args.window_size)
    if args.lr is not None:
        options["lr"] = args.lr
    optimizer = OPTIMIZERS[args.optimizer](model.parameters(), **options)
    output = args.output_dir or Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    print(f"{args.dataset} / {optimizer.__class__.__name__} / {device} / output={output}")
    if args.fake_data:
        print("Synthetic-data smoke test; accuracy is not a dataset benchmark.")
    train(model, train_loader, test_loader, optimizer, device, args.epochs, output)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(torch=torch.__version__, optimizer_class=optimizer.__class__.__name__)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
