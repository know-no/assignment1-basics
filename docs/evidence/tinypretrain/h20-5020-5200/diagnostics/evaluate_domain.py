"""Score the same sampled WikiText-2 validation targets at both checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import CTX, HELDOUT_SEED, aggregate, bootstrap, disjoint_windows, load_model, score, window_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("tokens", "checkpoint-5020", "checkpoint-5200", "output"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output already exists")
    torch.set_float32_matmul_precision("highest")
    data = np.memmap(args.tokens, dtype="<u4", mode="r")
    starts = disjoint_windows(len(data), 512, HELDOUT_SEED)
    result = {
        "corpus": "WikiText-2 raw-v1 validation",
        "token_sha256": hashlib.sha256(args.tokens.read_bytes()).hexdigest(),
        "corpus_tokens": len(data), "window_count": len(starts), "context": CTX,
        "seed": HELDOUT_SEED, "start_sha256": window_hash(starts), "checkpoints": {},
    }
    window_losses = {}
    for step, path in [(5020, args.checkpoint_5020), (5200, args.checkpoint_5200)]:
        model = load_model(path, step)
        scores = score(model, data, starts)
        result["checkpoints"][str(step)] = aggregate(scores)
        window_losses[step] = scores[0].mean(axis=1, dtype=np.float64)
        del model
    result["nll_5200_minus_5020"] = bootstrap(window_losses[5200] - window_losses[5020])
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
