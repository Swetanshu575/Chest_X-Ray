"""Train a chest X-ray classifier (Covid, Normal, Viral Pneumonia).

    python train.py --data "Xray dataset" --model cnn --epochs 15

The data folder needs `train/` and `test/`, each with one folder per class. Validation
images come out of `train/`, so the test images are used once, at the very end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

SIZE = 120
NORMALISE = transforms.Normalize([0.5] * 3, [0.5] * 3)
TRAIN_VIEW = transforms.Compose(
    [transforms.Resize((SIZE, SIZE)), transforms.RandomAffine(5, (0.03, 0.03)), transforms.ToTensor(), NORMALISE]
)
PLAIN_VIEW = transforms.Compose([transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), NORMALISE])


def make_model(kind: str, classes: int) -> nn.Module:
    if kind == "ann":  # the network used in the original notebook
        return nn.Sequential(nn.Flatten(), nn.Linear(SIZE * SIZE * 3, 64), nn.ReLU(), nn.Linear(64, classes))
    layers: list[nn.Module] = []
    channels = 3
    for width in (16, 32, 64, 128):
        layers += [nn.Conv2d(channels, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)]
        channels = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(channels, classes))


def split_indices(labels: list[int], share: float, seed: int) -> tuple[list[int], list[int]]:
    """Split each class separately, so small classes appear in both parts."""
    generator = torch.Generator().manual_seed(seed)
    train, held_out = [], []
    for label in sorted(set(labels)):
        rows = [i for i, value in enumerate(labels) if value == label]
        rows = [rows[i] for i in torch.randperm(len(rows), generator=generator)]
        cut = max(1, round(len(rows) * share))
        held_out += rows[:cut]
        train += rows[cut:]
    return train, held_out


@torch.inference_mode()
def confusion(model: nn.Module, loader: DataLoader, classes: int, device: str) -> torch.Tensor:
    """Rows are the true class and columns are the predicted class."""
    model.eval()
    table = torch.zeros(classes, classes, dtype=torch.long)
    for images, labels in loader:
        predicted = model(images.to(device)).argmax(1).cpu()
        for true, guess in zip(labels, predicted, strict=True):
            table[true, guess] += 1
    return table


def accuracy(table: torch.Tensor) -> float:
    return table.diag().sum().item() / max(table.sum().item(), 1)


def fit(data: Path, kind: str, epochs: int, rate: float, batch: int, seed: int, output: Path) -> torch.Tensor:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    augmented = ImageFolder(data / "train", TRAIN_VIEW)
    plain, test = ImageFolder(data / "train", PLAIN_VIEW), ImageFolder(data / "test", PLAIN_VIEW)
    if test.classes != plain.classes:
        raise SystemExit("train/ and test/ must contain the same class folders.")
    names = plain.classes
    train_rows, val_rows = split_indices(plain.targets, 0.2, seed)
    train_loader = DataLoader(Subset(augmented, train_rows), batch, shuffle=True)
    val_loader = DataLoader(Subset(plain, val_rows), batch)

    model = make_model(kind, len(names)).to(device)
    counts = torch.bincount(torch.tensor([plain.targets[i] for i in train_rows]), minlength=len(names)).float()
    loss_function = nn.CrossEntropyLoss(weight=(counts.sum() / (len(names) * counts)).to(device))
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for images, labels in train_loader:
            optimiser.zero_grad()
            loss = loss_function(model(images.to(device)), labels.to(device))
            loss.backward()
            optimiser.step()
            total += loss.item() * len(labels)
        score = accuracy(confusion(model, val_loader, len(names), device))
        print(f"epoch {epoch:>2}  loss {total / len(train_rows):.3f}  validation accuracy {score:.3f}")
        if score > best:
            best = score
            torch.save({"model": kind, "classes": names, "state": model.state_dict()}, output)

    model.load_state_dict(torch.load(output, weights_only=True)["state"])
    table = confusion(model, DataLoader(test, batch), len(names), device)
    print(f"\ntest accuracy {accuracy(table):.3f}")
    for row, name in enumerate(names):
        print(f"{name:<18} recall {table[row, row].item() / max(table[row].sum().item(), 1):.3f}  {table[row].tolist()}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a chest X-ray classifier.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=["ann", "cnn"], default="cnn")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--rate", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("model.pt"))
    args = parser.parse_args()
    fit(args.data, args.model, args.epochs, args.rate, args.batch, args.seed, args.output)
