"""Review-spam data from Levanon & Rosenfeld (2021). 7,076 Apontador reviews,
15 standardised features, labels +1 (legit) and -1 (spam).

Download with `python -m strategic.data`.
"""

import urllib.request
from pathlib import Path

import numpy as np

# github.com/SagiLevanon1/scmp, pinned to one commit
URL = ("https://raw.githubusercontent.com/SagiLevanon1/scmp/"
       "de7a61751bd6eb50d129e2b94778ecef08db6ca7/models/FINAL/vanilla_I/vanilla_vs_hardt")
DATA_DIR = Path("data/raw")
FILES = {"train": ("X.csv", "Y.csv"), "val": ("Xval.csv", "Yval.csv"),
         "test": ("Xtest.csv", "Ytest.csv")}

# cost vector (v_true in their code). -1 for features spammers gain by lowering
# (URLs, emails, ...), 1 for features that are costly to fake, 0.1 for cheap ones
ALPHA = np.array([-1, -1, -1, -1, -1, -1, -1, 1, 1, 0.1, 1, 0.1, 0.1, 1, 0.1])


def read_csv(name):
    return np.loadtxt(DATA_DIR / name, delimiter=",", skiprows=1)[:, 1:]  # drop the index column


def load(split):
    """X, y for "train", "val" or "test"."""
    x_file, y_file = FILES[split]
    return read_csv(x_file), read_csv(y_file).ravel().astype(int)


def population():
    """z, y for all 7,076 reviews (the population)."""
    X, y = zip(*[load(split) for split in FILES])
    return np.vstack(X) @ ALPHA, np.concatenate(y)


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for x_file, y_file in FILES.values():
        for name in (x_file, y_file):
            if not (DATA_DIR / name).exists():
                print("downloading", name)
                urllib.request.urlretrieve(f"{URL}/{name}", DATA_DIR / name)
    for split in FILES:
        X, y = load(split)
        print(f"{split}: {len(y)} reviews, {np.mean(y == 1):.1%} legit")
