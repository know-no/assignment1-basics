"""Paired, read-only diagnostics for the CS336 TinyStories 5020 and 5200 checkpoints."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from cs336_basics.full_llm import SimpleTransformer

CTX = 256
EOT = 50256
VOCAB = 50257
HELDOUT_SEED = 90261
TRAIN_SEED = 5489
BOOTSTRAP_SEED = 91983
BATCH = 4


def disjoint_windows(size, count, seed, forbidden=()):
    # A 256-target sample also reads its leading input: use disjoint 257-token spans.
    rng = np.random.RandomState(seed)
    starts = np.arange(rng.randint(0, CTX + 1), size - CTX, CTX + 1, dtype=np.int64)
    excluded = np.sort(np.array(forbidden, dtype=np.int64))
    if len(excluded):
        # The last forbidden span that starts by our inclusive end must end before us.
        preceding = np.searchsorted(excluded, starts + CTX, side="right") - 1
        starts = starts[(preceding < 0) | (excluded[preceding.clip(min=0)] + CTX < starts)]
    return np.sort(rng.choice(starts, count, replace=False))


def window_hash(starts):
    return hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest()


def load_model(path, step):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert checkpoint["iteration"] == step
    model = SimpleTransformer(d_model=256, num_heads=8, d_ff=1024, theta=10000.0,
                              max_seq_len=1024, vocab_size=VOCAB, context_length=CTX,
                              num_layers=6)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.cuda().float().eval()


def per_token_scores(logits, target):
    flat = logits.reshape(-1, logits.shape[-1])
    ids = target.reshape(-1)
    losses = cross_entropy(flat, ids, reduction="none").reshape(target.shape)
    top = torch.topk(flat, k=5, dim=-1, sorted=True).indices.eq(ids[:, None])
    return [x.cpu().numpy() for x in (losses, top[:, 0].reshape(target.shape),
                                       top.any(dim=-1).reshape(target.shape))]


@torch.inference_mode()
def score(model, data, starts, shortened=False):
    parts = [[], [], []]
    for offset in range(0, len(starts), BATCH):
        indices = starts[offset:offset+BATCH, None] + np.arange(CTX + 1)
        tokens = torch.from_numpy(data[indices].astype(np.int64)).cuda()
        x, y = tokens[:, :-1], tokens[:, 1:]
        if shortened:
            # Identical targets at original 0-based indices 192..255. The short prefix
            # exposes 65..128 tokens versus 193..256 in the full window.
            x, y = x[:, 128:], y[:, -64:]
        logits = model(x)
        scores = per_token_scores(logits[:, -64:, :] if shortened else logits, y)
        for dst, values in zip(parts, scores):
            dst.append(values)
    return tuple(np.concatenate(x, axis=0) for x in parts)


def aggregate(scores, mask=None):
    nll, top1, top5 = (v if mask is None else v[mask] for v in scores)
    if not nll.size:
        return {"n_tokens": 0, "nll": None, "ppl": None, "top1": None, "top5": None}
    mean = float(nll.mean(dtype=np.float64))
    return {"n_tokens": int(nll.size), "nll": mean, "ppl": math.exp(mean),
            "top1": float(top1.mean()), "top5": float(top5.mean())}


def bootstrap(differences):
    # All windows have equal length. Draw paired windows, not individual tokens.
    rng = np.random.RandomState(BOOTSTRAP_SEED)
    draws = rng.randint(len(differences), size=(4000, len(differences)))
    limits = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975])
    return {"mean": float(differences.mean()), "ci95": limits.tolist(),
            "n_windows": len(differences), "resamples": 4000, "seed": BOOTSTRAP_SEED}


def build_slices(valid, heldout):
    eot = np.flatnonzero(valid == EOT)
    starts = np.r_[0, eot + 1]
    ends = np.r_[eot, len(valid)]
    # Strip only a newline (GPT-2 id 198) immediately adjacent to a separator.
    # Keep the file's initial and trailing stories even though they have only one delimiter.
    begin_content, end_content = starts.copy(), ends.copy()
    left = starts[1:]
    left_ok = left < len(valid)
    begin_content[1:] += left_ok & (valid[left.clip(max=len(valid)-1)] == 198)
    right = ends[:-1] - 1
    right_ok = right >= 0
    end_content[:-1] -= right_ok & (valid[right.clip(min=0)] == 198)
    lengths = (end_content - begin_content).clip(min=0)
    thresholds = np.quantile(lengths[lengths > 0], [1/3, 2/3], method="inverted_cdf").astype(int)
    target_pos = heldout[:, None] + np.arange(1, CTX + 1)
    ids = np.searchsorted(eot, target_pos, side="left")
    eos = target_pos == ends[ids]
    content = (target_pos >= begin_content[ids]) & (target_pos < end_content[ids])
    newline = ~eos & ~content
    assert np.all(valid[target_pos[newline]] == 198)
    distance = target_pos - begin_content[ids]
    sizes = lengths[ids]
    masks = {
        "story_first16": content & (distance < 16),
        "story_body": content & (distance >= 16),
        "story_eot": eos,
        "boundary_newline": newline,
        "short_story_content": content & (sizes <= thresholds[0]),
        "mid_story_content": content & (sizes > thresholds[0]) & (sizes <= thresholds[1]),
        "long_story_content": content & (sizes > thresholds[1]),
    }
    assert np.all(sum(masks[k] for k in ("story_first16", "story_body", "story_eot", "boundary_newline")) == 1)
    assert np.all(sum(masks[k] for k in ("short_story_content", "mid_story_content", "long_story_content")) == content)
    for begin in range(0, CTX, 64):
        cols = (np.arange(CTX) >= begin) & (np.arange(CTX) < begin + 64)
        masks[f"positions_{begin+1}_{begin+64}"] = np.broadcast_to(cols, target_pos.shape)
    return masks, thresholds.tolist(), int((lengths > 0).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--checkpoint-5020", type=Path, required=True)
    p.add_argument("--checkpoint-5200", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("The output already exists")
    torch.set_float32_matmul_precision("highest")
    train, valid = [np.memmap(args.data_dir / f"TinyStoriesV2-GPT4-{name}.bpe.uint32.bin",
                              dtype=np.uint32, mode="r") for name in ("train", "valid")]
    monitor = np.random.RandomState(1337).randint(0, len(valid)-CTX, size=128, dtype=np.int64)
    heldout = disjoint_windows(len(valid), 512, HELDOUT_SEED, monitor)
    train_probe = disjoint_windows(len(train), 256, TRAIN_SEED)
    splits = {"monitor": (valid, monitor), "heldout": (valid, heldout), "train_probe": (train, train_probe)}
    masks, bounds, doc_count = build_slices(valid, heldout)
    report = {"window_count": {k: len(s) for k, (_, s) in splits.items()},
              "window_start_sha256_le_int64": {k: window_hash(s) for k, (_, s) in splits.items()},
              "seeds": {"monitor": 1337, "heldout": HELDOUT_SEED, "train_probe": TRAIN_SEED},
              "story_length_terciles_content_tokens": bounds,
              "story_definition": "Split at all EOTs, include initial and final segments, exclude EOT and its immediately adjacent LF tokens (id 198) from length and first16/body",
              "valid_source_nonempty_stories": doc_count, "checkpoints": {}}
    window_losses = {}
    for step, path in [(5020, args.checkpoint_5020), (5200, args.checkpoint_5200)]:
        model = load_model(path, step)
        record = {}
        for name, (data, starts) in splits.items():
            scores = score(model, data, starts)
            record[name] = aggregate(scores)
            print(step, name, record[name], flush=True)
            if name == "heldout":
                record["heldout_slices"] = {k: aggregate(scores, m) for k, m in masks.items()}
                window_losses[step] = scores[0].mean(axis=1, dtype=np.float64)
                if step == 5200:
                    short = score(model, data, starts, shortened=True)
                    full = tuple(x[:, -64:] for x in scores)
                    per_window = (short[0] - full[0]).mean(axis=1, dtype=np.float64)
                    record["context_last64"] = {"full": aggregate(full), "drop_first128": aggregate(short),
                                                "nll_short_minus_full": bootstrap(per_window)}
        report["checkpoints"][str(step)] = record
        del model
    report["heldout_nll_5200_minus_5020"] = bootstrap(window_losses[5200] - window_losses[5020])
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.output)
    print("Published", args.output, flush=True)


if __name__ == "__main__":
    main()
