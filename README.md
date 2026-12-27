# Chest X-ray Classifier

Sorts chest X-rays into three groups: Covid, Normal and Viral Pneumonia. It starts from a small network written in a notebook and adds a CNN with a cleaner way of measuring results.

[![CI](https://github.com/Swetanshu575/Chest_X-Ray/actions/workflows/ci.yml/badge.svg)](https://github.com/Swetanshu575/Chest_X-Ray/actions/workflows/ci.yml)

> A learning project on a very small dataset. It must not be used for diagnosis.

## Results so far

From [`notebooks/chest_xray_ann.ipynb`](notebooks/chest_xray_ann.ipynb): a network with one hidden layer of 64 units, trained for 10 epochs on 251 images.

| Epoch 10 | Accuracy |
| --- | --- |
| Training | 94% |
| Validation (50 images) | 88% |

Read these with care. With 50 validation images, one image is worth 2 points, and those images were taken from the test folder. `train.py` fixes this by taking validation images from the training folder and using the test images once. It has not been run on the full dataset yet, so there is no CNN score here.

## Run it

```bash
git clone https://github.com/Swetanshu575/Chest_X-Ray.git
cd Chest_X-Ray
pip install -r requirements.txt
python train.py --data "Xray dataset" --model cnn --epochs 15
```

The dataset is not included. Arrange it like this:

```text
Xray dataset/
├── train/
│   ├── Covid/
│   ├── Normal/
│   └── Viral Pneumonia/
└── test/
    └── (the same three folders)
```

Use `--model ann` for the notebook's network. The script prints test accuracy, recall for each class and a confusion matrix, then saves the best model as `model.pt`.

## Files

| File | Purpose |
| --- | --- |
| `train.py` | Training and evaluation |
| `notebooks/chest_xray_ann.ipynb` | The first version, with its output |
| `notebooks/customer_churn_ann.ipynb` | A separate exercise on bank customer churn |
| `tests/` | Tests on generated images |

The churn network reached 79.7% validation accuracy, and its accuracy stopped changing after the first epochs. That pattern suggests it learned to predict the larger class every time, so it is kept as an exercise and not as a result.

## Licence

[MIT](LICENSE)
