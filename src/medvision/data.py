"""PathMNIST download, integrity checking, and split loading."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

PATHMNIST_URL = "https://zenodo.org/records/10519652/files/pathmnist.npz?download=1"
PATHMNIST_MD5 = "a8b06965200029087d5bd730944a56c1"
CLASS_NAMES = (
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth muscle",
    "normal colon mucosa",
    "cancer-associated stroma",
    "colorectal adenocarcinoma epithelium",
)


@dataclass(frozen=True, slots=True)
class ImageSplit:
    images: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True, slots=True)
class PathMNIST:
    train: ImageSplit
    validation: ImageSplit
    test: ImageSplit


def md5_digest(path: str | Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_pathmnist(
    output_path: str | Path,
    *,
    url: str = PATHMNIST_URL,
    expected_md5: str = PATHMNIST_MD5,
    force: bool = False,
) -> Path:
    """Download the official archive and fail closed on an integrity mismatch."""

    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not force:
        actual = md5_digest(output)
        if actual == expected_md5:
            return output
        raise ValueError(
            f"{output} already exists with MD5 {actual}; expected {expected_md5}. "
            "Use --force only after checking the target."
        )

    partial = output.with_suffix(output.suffix + ".part")
    urllib.request.urlretrieve(url, partial)  # noqa: S310 - official/user-supplied URL
    actual = md5_digest(partial)
    if actual != expected_md5:
        partial.unlink(missing_ok=True)
        raise ValueError(f"Downloaded MD5 {actual}; expected {expected_md5}")
    partial.replace(output)
    return output


def _image_split(archive: np.lib.npyio.NpzFile, name: str) -> ImageSplit:
    image_key = f"{name}_images"
    label_key = f"{name}_labels"
    if image_key not in archive or label_key not in archive:
        raise ValueError(f"Archive is missing {image_key} or {label_key}")
    images = np.asarray(archive[image_key])
    labels = np.asarray(archive[label_key]).reshape(-1).astype(np.int64)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(f"{name} images and labels have different lengths")
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Expected RGB NHWC images for {name}; got {images.shape}")
    return ImageSplit(images=images, labels=labels)


def load_pathmnist(path: str | Path, *, verify_md5: bool = True) -> PathMNIST:
    source = Path(path)
    if verify_md5:
        actual = md5_digest(source)
        if actual != PATHMNIST_MD5:
            raise ValueError(f"PathMNIST MD5 {actual}; expected {PATHMNIST_MD5}")
    with np.load(source, allow_pickle=False) as archive:
        return PathMNIST(
            train=_image_split(archive, "train"),
            validation=_image_split(archive, "val"),
            test=_image_split(archive, "test"),
        )


def stratified_limit(
    split: ImageSplit,
    limit: int | None,
    *,
    seed: int,
) -> ImageSplit:
    """Select a deterministic class-stratified subset without reusing observations."""

    if limit is None or limit >= len(split.labels):
        return split
    if limit < len(np.unique(split.labels)):
        raise ValueError("limit must include at least one observation per class")
    selector = StratifiedShuffleSplit(n_splits=1, train_size=limit, random_state=seed)
    selected, _ = next(selector.split(np.zeros(len(split.labels)), split.labels))
    selected = np.sort(selected)
    return ImageSplit(images=split.images[selected], labels=split.labels[selected])
