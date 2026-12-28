"""Public datasets for the CarameLens notebooks, downloaded once and checked against a SHA-256.

Set ``CARAMELENS_DATA`` to a folder to choose where the archives are kept (default: ``~/.cache/caramelens``).
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {
    # name: (url, sha256, licence)
    "uci_har.zip": (
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
        "CC BY 4.0",
    ),
    "uci_beijing_air.zip": (
        "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip",
        "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4",
        "CC BY 4.0",
    ),
    "movielens_latest_small.zip": (
        "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
        "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436",
        "GroupLens research licence (non-commercial; see the dataset README)",
    ),
}


def _archive(name):
    folder = Path(os.environ.get("CARAMELENS_DATA", Path.home() / ".cache" / "caramelens"))
    path = folder / name
    url, sha, _ = SOURCES[name]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:  # noqa: S310 (fixed https URLs above)
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha:
        raise ValueError(f"{name}: SHA-256 {digest} does not match the recorded {sha}")
    return zipfile.ZipFile(path)


def har():
    """UCI Human Activity Recognition: 10,299 windows, 561 features, 30 subjects, 6 activities."""
    inner = zipfile.ZipFile(io.BytesIO(_archive("uci_har.zip").read("UCI HAR Dataset.zip")))
    base = "UCI HAR Dataset/"
    names = [ln.split(maxsplit=1)[1].strip() for ln in inner.read(base + "features.txt").decode().splitlines()]
    seen, cols = {}, []
    for n in names:  # a few source names repeat; keep them distinct by occurrence
        seen[n] = seen.get(n, 0) + 1
        cols.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    parts = []
    for split in ("train", "test"):
        X = pd.read_csv(io.BytesIO(inner.read(f"{base}{split}/X_{split}.txt")), sep=r"\s+", header=None, names=cols)
        extra = pd.DataFrame(
            {
                "subject": np.loadtxt(io.BytesIO(inner.read(f"{base}{split}/subject_{split}.txt")), dtype=int),
                "activity": np.loadtxt(io.BytesIO(inner.read(f"{base}{split}/y_{split}.txt")), dtype=int),
                "source_split": split,
            }
        )
        parts.append(pd.concat([X, extra], axis=1))
    return pd.concat(parts, ignore_index=True)


def beijing():
    """UCI Beijing multi-site air quality: hourly readings at 12 stations, March 2013 to February 2017."""
    inner = zipfile.ZipFile(io.BytesIO(_archive("uci_beijing_air.zip").read("PRSA2017_Data_20130301-20170228.zip")))
    files = sorted(n for n in inner.namelist() if n.endswith(".csv") and "/PRSA_Data_" in n and "__MACOSX" not in n)
    d = pd.concat([pd.read_csv(io.BytesIO(inner.read(n))) for n in files], ignore_index=True)
    d["time"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
    return d.drop(columns=["No", "year", "month", "day", "hour"])


def movielens():
    """MovieLens latest-small: 100,836 ratings by 610 users of 9,724 rated movies."""
    d = pd.read_csv(io.BytesIO(_archive("movielens_latest_small.zip").read("ml-latest-small/ratings.csv")))
    d["timestamp"] = pd.to_datetime(d.timestamp, unit="s")
    return d
