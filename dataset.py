"""Image-folder datasets and verification trials, using torch, NumPy, and Pillow.

Training layout: root/person_name/image.jpg. Inference also accepts a flat image
folder. Images keep the notebooks' RGB [0, 1] preprocessing; no resizing or
augmentation is applied. Trial files contain `image1 image2` or
`image1 image2 label` (0=different person, 1=same person), without a header.
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm", ".tif", ".tiff", ".webp"}


def image_paths(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No images found in {root}")
    return paths


def load_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.size != (32, 32):
            raise ValueError(f"Expected a 32x32 image, got {image.size}: {path}")
        array = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


class FaceDataset(Dataset):
    """Read labels from subdirectories using one shared class-to-index mapping."""

    def __init__(self, root, class_to_idx=None):
        self.root = Path(root)
        if not self.root.is_dir():
            raise ValueError(f"Image directory does not exist: {self.root}")
        directories = sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("."))
        self.class_to_idx = dict(class_to_idx) if class_to_idx is not None else {
            name: index for index, name in enumerate(directories)
        }
        if sorted(self.class_to_idx.values()) != list(range(len(self.class_to_idx))):
            raise ValueError("Class indices must be consecutive integers starting at zero.")
        unknown = set(directories) - set(self.class_to_idx)
        if unknown:
            raise ValueError(f"Unknown identity directories: {sorted(unknown)}")
        self.classes = [name for name, _ in sorted(self.class_to_idx.items(), key=lambda item: item[1])]
        self.samples = []
        for name in directories:
            paths = image_paths(self.root / name)
            self.samples.extend((path, self.class_to_idx[name]) for path in paths)
        if not self.samples:
            raise ValueError(f"No labeled images found in {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        return load_image(path), target


class ImageDataset(Dataset):
    """Return actual relative image names alongside tensors for inference."""

    def __init__(self, root, paths=None):
        self.root = Path(root)
        self.paths = image_paths(root) if paths is None else list(paths)
        if not self.paths:
            raise ValueError("The inference dataset contains no images.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        return load_image(path), path.relative_to(self.root).as_posix()


def read_trials(path):
    trials = []
    with Path(path).open() as handle:
        for number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) not in (2, 3):
                raise ValueError(f"Expected two image paths and an optional label at line {number}.")
            label = None
            if len(fields) == 3:
                if fields[2] not in {"0", "1"}:
                    raise ValueError(f"Expected a 0/1 verification label at line {number}.")
                label = int(fields[2])
            trials.append((fields[0], fields[1], label))
    if not trials:
        raise ValueError(f"No verification trials found in {path}")
    if any(trial[2] is None for trial in trials) and any(trial[2] is not None for trial in trials):
        raise ValueError("Verification trials must either all have labels or all omit labels.")
    return trials


def verification_dataset(root, trials):
    """Resolve trial paths, allowing unique basenames in a nested image folder."""
    root = Path(root)
    paths = image_paths(root)
    by_relative = {p.relative_to(root).as_posix(): p for p in paths}
    by_name = {}
    for path in paths:
        by_name.setdefault(path.name, []).append(path)
    resolved = {}
    for first, second, _ in trials:
        for name in (first, second):
            if name in resolved:
                continue
            if name in by_relative:
                resolved[name] = by_relative[name]
            elif len(by_name.get(name, [])) == 1:
                resolved[name] = by_name[name][0]
            else:
                raise ValueError(f"Trial image is missing or ambiguous: {name}")
    selected = sorted(set(resolved.values()))
    names = {name: path.relative_to(root).as_posix() for name, path in resolved.items()}
    return ImageDataset(root, selected), names
