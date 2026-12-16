"""Shared storage for rendered and recorded causal frame triples."""

import numpy as np

from .spec import HEIGHT, WIDTH

MAX_NOTES = 24
# x, y, class, seconds until arrival, remaining time, touchdown x/y, angle, id
LABELS = 9
IMAGE_SHAPE = (HEIGHT, WIDTH, 9)
TARGET_SHAPE = (MAX_NOTES, LABELS)


def allocate(dest, total):
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "complete").unlink(missing_ok=True)
    for name, dtype, shape in (
        ("frames.u8", "uint8", IMAGE_SHAPE),
        ("labels.f32", "float32", TARGET_SHAPE),
        ("sources.i32", "int32", (2,)),
    ):
        with (dest / name).open("wb") as f:
            f.truncate(total * int(np.prod(shape)) * np.dtype(dtype).itemsize)


def arrays(dest):
    total = int((dest / "complete").read_text())
    return (
        np.memmap(dest / "frames.u8", dtype="uint8", mode="r", shape=(total, *IMAGE_SHAPE)),
        np.memmap(dest / "labels.f32", dtype="float32", mode="r", shape=(total, *TARGET_SHAPE)),
        np.memmap(dest / "sources.i32", dtype="int32", mode="r", shape=(total, 2)),
    )


def writable(dest, total):
    return (
        np.memmap(dest / "frames.u8", dtype="uint8", mode="r+", shape=(total, *IMAGE_SHAPE)),
        np.memmap(dest / "labels.f32", dtype="float32", mode="r+", shape=(total, *TARGET_SHAPE)),
        np.memmap(dest / "sources.i32", dtype="int32", mode="r+", shape=(total, 2)),
    )


class MixedImages:
    """Gather a shuffled batch from two memory maps without concatenating the full caches."""

    def __init__(self, rendered, recorded):
        self.rendered = rendered
        self.recorded = recorded

    def __len__(self):
        return len(self.rendered) + len(self.recorded)

    def __getitem__(self, indices):
        indices = np.asarray(indices)
        split = len(self.rendered)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(self)):
            raise IndexError("Expected an array of valid window indices")
        result = np.empty((len(indices), *IMAGE_SHAPE), dtype=np.uint8)
        left = indices < split
        result[left] = self.rendered[indices[left]]
        result[~left] = self.recorded[indices[~left] - split]
        return result


def blend(rendered, recorded):
    images, labels, sources = rendered
    extra, targets, ids = recorded
    if not set(np.unique(ids[:, 0])) <= set(np.unique(sources[:, 0])):
        raise ValueError("A recorded chart is outside its rendered partition")
    return (MixedImages(images, extra), np.concatenate((labels, targets)), np.concatenate((sources, ids)))
