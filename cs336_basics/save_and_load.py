import mmap
import os
from pathlib import Path
import tempfile
from typing import IO, BinaryIO

import numpy as np
import torch


def save(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
    *,
    save_sampling_state: bool = False,
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": int(iteration),
    }
    if save_sampling_state:
        name, keys, pos, has_gauss, cached = np.random.get_state()
        checkpoint["numpy_rng"] = (name, keys.tolist(), pos, has_gauss, cached)
    if not isinstance(out, (str, os.PathLike)):
        torch.save(checkpoint, out)
        return

    path = Path(out)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temp_path = Path(handle.name)
    try:
        with handle:
            torch.save(checkpoint, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    restore_sampling_state: bool = False,
) -> int:
    if isinstance(src, (str, os.PathLike)):
        with open(src, "rb") as f:
            with mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ) as mm:
                checkpoint = torch.load(mm, map_location="cpu")
    else:
        checkpoint = torch.load(src, map_location="cpu")

    model_state = checkpoint.get("model_state_dict", checkpoint.get("model"))
    optimizer_state = checkpoint.get("optimizer_state_dict", checkpoint.get("optimizer"))
    if model_state is None or optimizer_state is None:
        raise KeyError("Checkpoint must contain model and optimizer states.")

    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)
    if restore_sampling_state and "numpy_rng" in checkpoint:
        name, keys, pos, has_gauss, cached = checkpoint["numpy_rng"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    return int(checkpoint["iteration"])
