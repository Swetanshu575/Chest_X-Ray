import pytest
import torch
from PIL import Image

import train

CLASSES = {"Covid": (200, 40, 40), "Normal": (40, 200, 40), "Viral Pneumonia": (40, 40, 200)}


@pytest.fixture
def data(tmp_path):
    """Three plainly different colours, so a working training loop must learn them."""
    for part, count in (("train", 10), ("test", 4)):
        for name, color in CLASSES.items():
            folder = tmp_path / part / name
            folder.mkdir(parents=True)
            for n in range(count):
                Image.new("RGB", (130, 130), tuple(c + n for c in color)).save(folder / f"{n}.png")
    return tmp_path


@pytest.mark.parametrize("kind", ["ann", "cnn"])
def test_output_shape(kind):
    assert train.make_model(kind, 3).eval()(torch.zeros(2, 3, train.SIZE, train.SIZE)).shape == (2, 3)


def test_split_keeps_every_class_and_never_overlaps():
    labels = [0] * 10 + [1] * 5
    kept, held_out = train.split_indices(labels, 0.2, 0)
    assert not set(kept) & set(held_out) and len(kept) + len(held_out) == 15
    assert {labels[i] for i in held_out} == {0, 1}


def test_training_learns_an_easy_problem(data, tmp_path):
    table = train.fit(data, "cnn", 6, 3e-3, 8, 0, tmp_path / "model.pt")
    assert table.sum() == 12 and train.accuracy(table) > 0.9
