"""CPU continuation of the saved TinyStories step-4000 experiment."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
sys.path.insert(0, str(ROOT))
from cs336_basics import train
from cs336_basics.generation import decode_text


SOURCE = ROOT / "checkpoints/latest.pt"
CONFIG = ROOT / "checkpoints/train_config.json"
LATEST = OUT / "latest.pt"
FIRST, GATE, LAST = 4000, 4400, 5000
TRAIN_SEED, VAL_SEED = 1338, 1337
MICRO = 4
VAL_BATCH, VAL_BATCHES = 2, 64
PREFIXES = ("Once upon a time, a little rabbit found", "Lily wanted to help her friend, but")


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False), flush=True)


def evaluate(model, tokenizer, val, step):
    sampling_state = np.random.get_state()
    try:
        np.random.seed(VAL_SEED)
        with torch.inference_mode():
            loss = train.eval_loss(model, val, VAL_BATCH, 256, "cpu", VAL_BATCHES)
            stories = [
                decode_text(model, tokenizer, prompt, 48, temperature=0.8, top_p=0.9,
                            generator=torch.Generator().manual_seed(1234 + i))
                for i, prompt in enumerate(PREFIXES)
            ]
    finally:
        np.random.set_state(sampling_state)
    if not math.isfinite(loss):
        raise ArithmeticError(f"Nonfinite validation loss at step {step}")
    if step == FIRST and not math.isclose(loss, 3.786527670919895, abs_tol=2e-5):
        raise ValueError(f"Original checkpoint failed fixed-window verification: {loss}")
    result = {"val_loss": loss, "windows": VAL_BATCH * VAL_BATCHES, "stories": stories}
    log("eval", step=step, **result)
    return result


def archive(step):
    target = OUT / f"step-{step}.pt"
    if step > FIRST and step % 200 == 0 and not target.exists():
        os.link(LATEST, target)


def save(step, model, optimizer, history, cfg):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    state = dict(iteration=step, model_state_dict=model.state_dict(),
                 optimizer_state_dict=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                 numpy_rng=(name, keys.tolist(), pos, has_gauss, cached),
                 fixed_eval=history, source_config=cfg, train_seed=TRAIN_SEED)
    tmp = OUT / "latest.pt.tmp"
    with tmp.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, LATEST)
    archive(step)
    log("saved", step=step, path=str(LATEST))


def gate_passed(history):
    return history[FIRST]["val_loss"] > history[4200]["val_loss"] > history[GATE]["val_loss"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true", help="Verify the initial weights without reading train data")
    parser.add_argument("--train-file", type=Path, help="Restored full uint32 training token file")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(TRAIN_SEED)
    np.random.seed(TRAIN_SEED)
    cfg = json.loads(CONFIG.read_text())
    if (cfg["batch_size"], cfg["context_length"], cfg["device"]) != (32, 256, "cpu"):
        raise ValueError("Unexpected source configuration")
    model_keys = ("d_model", "num_heads", "d_ff", "theta", "max_seq_len", "vocab_size", "context_length", "num_layers")
    model = train.SimpleTransformer(**{k: cfg[k] for k in model_keys})
    optimizer = train.AdamWOptimizer(model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
                                     eps=cfg["eps"], weight_decay=cfg["weight_decay"])
    source = LATEST if LATEST.exists() else SOURCE
    ckpt = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    step = ckpt["iteration"]
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if (len(optimizer.state) != len(list(model.parameters())) or
            any(int(state["step"]) != step for state in optimizer.state.values())):
        raise ValueError("Model and AdamW checkpoint steps disagree")
    history = ckpt.get("fixed_eval", {})
    if source == SOURCE:
        if step != FIRST or any(OUT.glob("step-*.pt")):
            raise ValueError("Original checkpoint or run directory is inconsistent")
    else:
        if ckpt["source_config"] != cfg or not (FIRST <= step <= LAST):
            raise ValueError("Run checkpoint and source configuration disagree")
        name, keys, pos, has_gauss, cached = ckpt["numpy_rng"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
        torch.set_rng_state(ckpt["torch_rng"])
        archive(step)
    del ckpt
    log("loaded", path=str(source), step=step, effective_batch=32, microbatch=MICRO,
        context_length=256, train_seed=TRAIN_SEED, val_seed=VAL_SEED, threads=args.threads)
    if step == LAST or (step >= GATE and not gate_passed(history)):
        log("finished", step=step, decision="completed" if step == LAST else "pause_for_review")
        return
    val_path = ROOT / cfg["dataset"].split(" val=")[1]
    val = train.open_token_array(val_path, cfg["token_dtype"])
    tokenizer = train.load_bpe_tokenizer(ROOT / cfg["tokenizer_vocab_path"], ROOT / cfg["tokenizer_merges_path"],
                                         cfg["tokenizer_special_tokens"])
    if FIRST not in history:
        history[FIRST] = evaluate(model, tokenizer, val, FIRST)
        save(step, model, optimizer, history, cfg)
    if args.baseline_only:
        return
    train_path = args.train_file or ROOT / cfg["dataset"].split("train=")[1].split(" val=")[0]
    if train_path.resolve() == val_path.resolve():
        raise ValueError("Training and validation must use separate files")
    data = train.open_token_array(train_path, cfg["token_dtype"])
    if int(data.max()) >= cfg["vocab_size"]:
        raise ValueError("Training token id outside vocabulary")
    log("training", train_path=str(train_path), train_tokens=len(data), val_path=str(val_path), val_tokens=len(val))
    model.train()
    while step < LAST:
        started = time.monotonic()
        lr = train.schedule_learning_rate(step, cfg["learning_rate"], cfg["min_learning_rate"],
                                          cfg["warmup_iters"], cfg["cosine_cycle_iters"])
        train.set_learning_rate(optimizer, lr)
        x, y = train.sample_batch(data, 32, 256, "cpu")
        optimizer.zero_grad()
        step_loss = 0.0
        for micro_x, micro_y in zip(x.split(MICRO), y.split(MICRO)):
            logits = model(micro_x)
            loss = train._cross_entropy_loss(logits.reshape(-1, cfg["vocab_size"]), micro_y.reshape(-1))
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise ArithmeticError(f"Nonfinite train loss before update {step + 1}")
            fraction = len(micro_x) / len(x)
            (loss * fraction).backward()
            step_loss += loss_value * fraction
            del logits, loss
        train._clip_gradients(model.parameters(), cfg["grad_clip"])
        optimizer.step()
        step += 1
        log("step", step=step, train_loss=step_loss, lr=lr, seconds=round(time.monotonic() - started, 3))
        if step % 200 == 0:
            history[step] = evaluate(model, tokenizer, val, step)
        if step % 25 == 0:
            save(step, model, optimizer, history, cfg)
        if step == GATE:
            proceed = gate_passed(history)
            log("decision", step=step, decision="continue_to_5000" if proceed else "pause_for_review",
                rule="fixed_val_loss[4000] > fixed_val_loss[4200] > fixed_val_loss[4400]")
            if not proceed:
                break
    log("finished", step=step, decision="completed" if step == LAST else "pause_for_review")


if __name__ == "__main__":
    with Path(__file__).open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("Another instance of this runner holds the run lock")
        main()
