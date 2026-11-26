"""Score immutable checkpoint snapshots on CPU and publish fixed-window metrics to Hope."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from cs336_basics.full_llm import SimpleTransformer


def fixed_windows(path, length, count, seed, *, disjoint=False):
    data = np.memmap(path, mode="r", dtype=np.uint32)
    rng = np.random.RandomState(seed)
    if disjoint:
        # Match the historical fixed training probe, including its starting grid.
        grid = np.arange(rng.randint(0, length + 1), len(data) - length, length + 1, dtype=np.int64)
        starts = np.sort(rng.choice(grid, count, replace=False))
    else:
        # Match eval_loss/sample_batch in train.py, including the upper bound.
        starts = rng.randint(0, len(data) - length, size=count, dtype=np.int64)
    ids = data[starts[:, None] + np.arange(length + 1)]
    digest = hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest()
    return torch.from_numpy(ids.astype(np.int64)), digest


@torch.inference_mode()
def score(model, windows, batch_size, *, entropy=False):
    nll_sum = entropy_sum = 0.0
    for batch in windows.split(batch_size):
        logits = model(batch[:, :-1]).flatten(0, 1)
        targets = batch[:, 1:].reshape(-1, 1)
        logp = F.log_softmax(logits, dim=-1)
        nll_sum -= logp.gather(1, targets).sum(dtype=torch.float64).item()
        if entropy:
            # Sum over the full vocabulary per position, then average over target positions.
            entropy_sum -= logp.exp().mul_(logp).sum(dim=-1).sum(dtype=torch.float64).item()
    count = windows.shape[0] * (windows.shape[1] - 1)
    return nll_sum / count, entropy_sum / count if entropy else None


def snapshot(path, previous):
    # Some shared filesystems invalidate open handles when latest.pt is replaced.
    # Stage one generation locally before PyTorch seeks inside its zip archive.
    with path.open("rb") as source:
        def identity(stat):
            return (path, stat.st_ino, stat.st_mtime_ns, stat.st_size)

        version = identity(os.fstat(source.fileno()))
        if version == previous:
            return version, None
        with tempfile.NamedTemporaryFile(prefix="tinypretrain-eval-", suffix=".pt") as local:
            shutil.copyfileobj(source, local, length=4 * 1024 * 1024)
            local.flush()
            if local.tell() != version[-1] or identity(path.stat()) != version:
                raise OSError("checkpoint changed while staging")
            checkpoint = torch.load(local.name, map_location="cpu", weights_only=True, mmap=True)
            return version, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not os.environ.get("AFO_APPID") or os.environ.get("HOPE_TRACKING_RANK") != "1":
        parser.error("Run in the Hope worker with a dedicated evaluation rank (1)")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Set CUDA_VISIBLE_DEVICES='' for this CPU evaluator")
    from hope import tracking

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    directory = args.run_dir / "fixed_eval"
    directory.mkdir(exist_ok=True)
    lock = (Path(tempfile.gettempdir()) / f"fixed-eval-{os.environ['AFO_APPID']}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((args.run_dir / "train_config.json").read_text())
    length = cfg["context_length"]
    batch = cfg["eval_batch_size"]
    val, val_hash = fixed_windows(args.val_data, length, batch * cfg["eval_iters"], cfg["fixed_eval_seed"])
    train, train_hash = fixed_windows(args.train_data, length, 256, 5489, disjoint=True)
    model_args = {k: cfg[k] for k in ("d_model", "num_heads", "d_ff", "theta", "max_seq_len", "vocab_size", "context_length", "num_layers")}
    model = SimpleTransformer(**model_args).cpu().eval()
    print(f"CPU fixed evaluation: train={len(train)} val={len(val)} length={length} threads={args.threads}", flush=True)

    def publish(row):
        for tag, value in row["metrics"].items():
            tracking.log_metric(tag, value, step=row["step"])

    progress = -1
    try:
        for record in sorted(directory.glob("step-*.json"), key=lambda p: int(p.stem.split("-")[1])):
            row = json.loads(record.read_text())
            if (row["train_windows_sha256"], row["val_windows_sha256"]) != (train_hash, val_hash):
                raise ValueError(f"Window identity differs from {record}")
            publish(row)
            progress = row["step"]
        signature = None
        while progress < cfg["total_iters"]:
            path = args.baseline if progress < 0 else args.run_dir / "latest.pt"
            try:
                signature, checkpoint = snapshot(path, signature)
            except OSError as exc:
                print(f"Retrying checkpoint snapshot: {exc}", flush=True)
                time.sleep(10)
                continue
            if checkpoint is None:
                time.sleep(10)
                continue
            step = int(checkpoint["iteration"])
            if step > progress:
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            del checkpoint
            if step <= progress:
                continue
            train_loss, _ = score(model, train, batch)
            val_loss, val_entropy = score(model, val, batch, entropy=True)
            row = {"step": step, "train_windows_sha256": train_hash, "val_windows_sha256": val_hash,
                   "train_targets": len(train) * length, "val_targets": len(val) * length,
                   "metrics": {"fixed_window/train_loss": train_loss, "fixed_window/val_loss": val_loss,
                               "validation/predictive_entropy": val_entropy}}
            record = directory / f"step-{step}.json"
            tmp = record.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
            os.replace(tmp, record)
            publish(row)
            progress = step
            print(json.dumps(row), flush=True)
    finally:
        tracking.safe_close()
        lock.close()


if __name__ == "__main__":
    main()
