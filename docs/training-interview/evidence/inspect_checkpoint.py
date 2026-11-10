"""Read-only local checkpoint inspection; tiny current-code smoke check, not a benchmark."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from cs336_basics.full_llm import SimpleTransformer
from cs336_basics.cross_entropy_loss import cross_entropy_loss

torch.set_num_threads(4)
torch.manual_seed(1337)
config_path = ROOT / "checkpoints/train_config.json"
checkpoint_path = ROOT / "checkpoints/latest.pt"
config = json.loads(config_path.read_text())
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
state = checkpoint["model_state_dict"]
optim = checkpoint["optimizer_state_dict"]
model_keys = ["d_model", "num_heads", "d_ff", "theta", "max_seq_len", "vocab_size", "context_length", "num_layers"]
model = SimpleTransformer(**{k: config[k] for k in model_keys})
loaded = model.load_state_dict(state, strict=True)
model.eval()
val_path = ROOT / "data/tokenized/TinyStoriesV2-GPT4-valid.bpe.uint32.bin"
data = np.memmap(val_path, dtype=np.uint32, mode="r")
length = 64
starts = [0, len(data) // 3, 2 * len(data) // 3, len(data) - length - 1]
losses = []
finite = []
with torch.no_grad():
    for start in starts:
        ids = torch.tensor(np.array(data[start:start + length + 1], dtype=np.int64))
        logits = model(ids[:-1].unsqueeze(0))
        finite.append(bool(torch.isfinite(logits).all()))
        losses.append(float(cross_entropy_loss(logits.reshape(-1, config["vocab_size"]), ids[1:])))

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

result = {
    "inspection_date_asia_shanghai": "2026-10-26",
    "torch_version": torch.__version__,
    "repository_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "source_note": "Current working tree includes pre-existing uncommitted model edits; not reconstructed historical training source.",
    "config": config,
    "checkpoint_sha256": sha256(checkpoint_path),
    "config_sha256": sha256(config_path),
    "checkpoint_bytes": checkpoint_path.stat().st_size,
    "checkpoint_keys": list(checkpoint),
    "iteration": checkpoint["iteration"],
    "parameter_tensor_count": len(state),
    "parameter_count": sum(t.numel() for t in state.values()),
    "parameter_dtypes": sorted({str(t.dtype) for t in state.values()}),
    "all_parameters_finite": all(bool(torch.isfinite(t).all()) for t in state.values()),
    "optimizer_steps": sorted({int(s["step"]) for s in optim["state"].values()}),
    "nonzero_first_moment_tensor_count": sum(bool((s["m"] != 0).any()) for s in optim["state"].values()),
    "optimizer_groups": [{k: v for k, v in group.items() if k != "params"} for group in optim["param_groups"]],
    "strict_load": str(loaded),
    "train_token_file_exists": (ROOT / "data/tokenized/TinyStoriesV2-GPT4-train.bpe.uint32.bin").exists(),
    "validation": {"bytes": val_path.stat().st_size, "tokens": len(data), "min_id": int(data.min()), "max_id": int(data.max())},
    "current_cpu_smoke": {"batch_size": 1, "context_length": length, "starts": starts, "target_tokens": len(starts) * length, "losses": losses, "mean_loss": sum(losses) / len(losses), "all_logits_finite": all(finite), "scope": "Four fixed windows on remaining validation file; NOT historical validation metric or full evaluation."},
}
print(json.dumps(result, ensure_ascii=False, indent=2))
