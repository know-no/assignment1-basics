"""Read-only paired context probes on step 5200: identical last 64 next-token targets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from cs336_basics.full_llm import SimpleTransformer

SEED = 1412593
EOT = 50256
TAIL = 64


def make_model(state, context):
    model = SimpleTransformer(d_model=256, num_heads=8, d_ff=1024, theta=10000.0,
                              max_seq_len=1024, vocab_size=50257, context_length=context, num_layers=6)
    model.load_state_dict(state, strict=True)
    return model.float().cuda().eval()


def story_bounds(data):
    separators = np.flatnonzero(data == EOT)
    first = np.r_[0, separators + 1]
    end = np.r_[separators, len(data)]
    for i in range(len(first)):
        while first[i] < end[i] and data[first[i]] == 198:
            first[i] += 1
        while first[i] < end[i] and data[end[i] - 1] == 198:
            end[i] -= 1
    return first, end


def tokens_at(data, starts, width):
    ix = starts[:, None] + np.arange(width)
    return torch.from_numpy(data[ix].astype(np.int64)).cuda()


def rejection(model, ids, length):
    try:
        model(ids[:, :length])
    except ValueError as e:
        if "exceeds context_length" not in str(e):
            raise
        return str(e)
    raise AssertionError(f"unexpectedly accepted length {length}")


def ci(delta):
    if len(delta) < 20:
        return None
    rng = np.random.RandomState(SEED)
    indexes = rng.randint(len(delta), size=(4000, len(delta)))
    return np.quantile(delta[indexes].mean(axis=1), [.025, .975]).tolist()


def probe(name, data, starts, contexts, models):
    max_len = max(contexts)
    n = len(starts)
    by_length = {k: [] for k in contexts}
    contains_eot = 0
    crossing_tail = 0
    for i in range(0, n, 2):
        ids = tokens_at(data, starts[i:i+2], max_len+1)
        contains_eot += int((ids == EOT).any(dim=-1).sum())
        crossing_tail += int((ids[:, -TAIL:] == EOT).any(dim=-1).sum())
        targets = ids[:, -TAIL:]
        for k in contexts:
            model = models[256 if k == 256 else 1024]
            x = ids[:, -(k+1):-1]
            logits = model(x)[:, -TAIL:, :]
            loss = cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
            top1 = logits.argmax(dim=-1).eq(targets)
            by_length[k].append(torch.stack([loss.reshape_as(targets).double().mean(-1),
                                             top1.double().mean(-1)], dim=1).cpu().numpy())
            del logits
    stats = {k: np.concatenate(by_length[k]) for k in contexts}
    results = {}
    for k in contexts:
        nll = stats[k][:, 0]
        delta = nll - stats[256][:, 0]
        results[k] = {"nll": float(nll.mean()), "top1": float(stats[k][:, 1].mean()),
                      "nll_minus_256": float(delta.mean()),
                      "paired_unit_bootstrap_ci95": ci(delta) if k != 256 else None,
                      "paired_nll_deltas_if_few": delta.tolist() if n < 20 and k != 256 else None}
    if name.startswith("story"):
        assert contains_eot == 0
    print(name, n, results[max_len]["nll_minus_256"], flush=True)
    return {"n_units": n, "n_targets": n * TAIL, "units_containing_eot": contains_eot,
            "units_with_eot_in_scored_targets": crossing_tail, "contexts": results,
            "start_sha256_i8le": hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest()}


@torch.inference_mode()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--valid", required=True, type=Path)
    a.add_argument("--checkpoint", required=True, type=Path)
    a.add_argument("--output", required=True, type=Path)
    args = a.parse_args()
    if args.output.exists():
        a.error("The output already exists")
    torch.set_float32_matmul_precision("highest")
    data = np.memmap(args.valid, dtype="<u4", mode="r")
    ck = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    assert ck["iteration"] == 5200
    models = {n: make_model(ck["model_state_dict"], n) for n in (256, 1024)}
    assert len(list(models[1024].parameters())) == 57
    ids = tokens_at(data, np.array([0]), 1025)
    a256, b256 = (model(ids[:, :256]) for model in models.values())
    assert torch.allclose(a256, b256, rtol=1e-6, atol=1e-6)
    full = models[1024](ids[:, :1024])
    checks = {"256_input_logits_shape": list(a256.shape), "1024_input_logits_shape": list(full.shape),
              "1024_logits_finite": bool(torch.isfinite(full).all()),
              "max_abs_256_logits_between_configs": float((a256-b256).abs().max()),
              "original_guard": rejection(models[256], ids, 257), "extended_guard": rejection(models[1024], ids, 1025)}
    assert checks["1024_logits_finite"]
    del full, a256, b256
    start, end = story_bounds(data)
    lengths = end - start
    rng = np.random.RandomState(SEED)
    result = {"step": 5200, "seed": SEED, "forward_checks": checks,
              "valid_nonempty_stories": int(np.count_nonzero(lengths)),
              "longest_content_tokens": int(lengths.max()), "same_story_probe_scores_last_64_content_tokens": True,
              "eligible_513_content_tokens": int((lengths >= 513).sum()),
              "eligible_1025_content_tokens": int((lengths >= 1025).sum())}
    for width in (512, 1024):
        eligible = np.flatnonzero(lengths >= width + 1)
        if not len(eligible):
            continue
        chosen = np.sort(rng.choice(eligible, min(256, len(eligible)), replace=False))
        starts = end[chosen] - (width + 1)
        assert np.all(starts >= start[chosen])
        contexts = [256, 512] if width == 512 else [256, 512, 1024]
        name = f"story_{width}"
        result[name] = probe(name, data, starts, contexts, models)
    grid = np.arange(rng.randint(0, 1025), len(data)-1024, 1025, dtype=np.int64)
    starts = np.sort(rng.choice(grid, 192, replace=False))
    result["token_stream_1024"] = probe("token_stream", data, starts, [256, 512, 1024], models)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
