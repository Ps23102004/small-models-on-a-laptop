#!/usr/bin/env python3
"""Standalone SFT trainer (LoRA or full fine-tune) for the model families in families.py."""
from __future__ import annotations

import argparse, collections, gc, hashlib, importlib.metadata, json, math, os, platform, random, re, sys, time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import families  # noqa: E402
from prepare_openmath import (  # noqa: E402
    BARE_SUFFIX, assert_eos_supervision, atomic_write_json, build_training_example,
    canon_hash, read_jsonl, sha256_file,
)

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REV = families.REVISIONS[MODEL_ID]
DEFAULT_MAX_LEN = 2048
LM_HEAD_CHUNK_SIZE = 1024
REQUIRED_ROW_KEYS = ("id", "question", "solution", "source")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LORA_ARTIFACTS = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
_FULL_ARTIFACTS = ("config.json", "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")

def verify_data_sha256(path: Path, expected_hex: str) -> str:
    actual, want = sha256_file(path), expected_hex.strip().lower()
    if actual != want:
        raise RuntimeError(f"Data SHA-256 mismatch for {path}: expected {want}, got {actual}")
    return actual

def load_protected_sets(paths: Sequence[Path]) -> Tuple[Set[str], Set[str], List[Dict[str, Any]]]:
    if not paths:
        raise RuntimeError("At least one --protected file is required")
    all_ids: Set[str] = set()
    all_hashes: Set[str] = set()
    meta: List[Dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Protected file not found: {p}")
        digest, ids, hashes = sha256_file(p), set(), set()
        if p.suffix.lower() == ".jsonl":
            for ln, row in enumerate(read_jsonl(p), 1):
                if not isinstance(row, dict):
                    raise RuntimeError(f"{p}:{ln}: protected JSONL row must be an object")
                q = row.get("question")
                if not isinstance(q, str) or not q.strip():
                    raise RuntimeError(f"{p}:{ln}: protected JSONL row missing non-empty string 'question'")
                hashes.add(canon_hash(q))
                if row.get("id") is not None:
                    rid = row["id"]
                    if not isinstance(rid, str) or not rid.strip():
                        raise RuntimeError(f"{p}:{ln}: protected JSONL 'id' must be a non-empty string")
                    ids.add(rid)
        else:
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{p}: malformed protected JSON: {exc}") from exc
            if not isinstance(obj, dict) or "ids" not in obj or "canon_hashes" not in obj:
                raise RuntimeError(f"{p}: protected JSON must be an object containing 'ids' and 'canon_hashes'")
            raw_ids, raw_hashes = obj["ids"], obj["canon_hashes"]
            if not isinstance(raw_ids, list):
                raise RuntimeError(f"{p}: protected 'ids' must be a list of strings")
            if not isinstance(raw_hashes, list):
                raise RuntimeError(f"{p}: protected 'canon_hashes' must be a list of 64-hex strings")
            for idx, x in enumerate(raw_ids):
                if not isinstance(x, str) or not x.strip():
                    raise RuntimeError(f"{p}: protected ids[{idx}] must be a non-empty string")
                ids.add(x)
            for idx, h in enumerate(raw_hashes):
                if not isinstance(h, str):
                    raise RuntimeError(f"{p}: protected canon_hashes[{idx}] must be a string")
                norm = h.strip().lower()
                if not _HEX64_RE.fullmatch(norm):
                    raise RuntimeError(f"{p}: protected canon_hashes[{idx}] must be a 64-character hex string, got {h!r}")
                hashes.add(norm)
        if not ids and not hashes:
            raise RuntimeError(f"{p}: protected file is empty (no ids or canon_hashes)")
        all_ids |= ids; all_hashes |= hashes
        meta.append({"path": str(p), "sha256": digest, "ids_count": len(ids), "hashes_count": len(hashes)})
        print(f"[protected] {p}: ids={len(ids)} canon_hashes={len(hashes)} sha256={digest[:12]}")
    if not all_ids and not all_hashes:
        raise RuntimeError("Protected set union is empty")
    print(f"[protected] total unique: ids={len(all_ids)} canon_hashes={len(all_hashes)}")
    return all_ids, all_hashes, meta

def check_protected(rows: Sequence[Dict[str, Any]], prot_ids: Set[str], prot_hashes: Set[str]) -> None:
    id_hits = [str(r["id"]) for r in rows if str(r["id"]) in prot_ids]
    hash_hits = [str(r["id"]) for r in rows if canon_hash(r["question"]) in prot_hashes]
    if id_hits or hash_hits:
        raise RuntimeError(f"Protected overlap: id_hits={len(id_hits)} ({id_hits[:5]}) hash_hits={len(hash_hits)} ({hash_hits[:5]})")
    print(f"[protected] checked {len(rows)} training rows: 0 overlaps")

def prepare_examples(rows: Sequence[Dict[str, Any]], tok: Any, max_len: int) -> Tuple[List[Dict[str, Any]], int]:
    kept, dropped = [], 0
    for r in rows:
        ex, _pl, _tl, total = build_training_example(r["question"], r["solution"], tok, thinking=False, max_seq_len=max_len)
        if ex is None:
            if total > max_len:
                dropped += 1; continue
            raise RuntimeError(f"Empty target tokens for row id={r['id']}")
        assert_eos_supervision(ex, tok, label=str(r["id"]))
        ex["id"] = str(r["id"]); kept.append(ex)
    if not kept:
        raise RuntimeError("No training examples remain after length filtering")
    for idx, ex in enumerate(kept[:3]):
        sup = [t for t in ex["labels"] if t != -100]
        print(f"[sample {idx}] id={ex['id']} sup_tok={len(sup)} text={tok.decode(sup, skip_special_tokens=False)!r}")
    print(f"[data] kept={len(kept)} dropped_over_len={dropped} max_len={max_len}")
    return kept, dropped

def split_train_val(items: Sequence[Any], val_frac: float, seed: int) -> Tuple[List[Any], List[Any]]:
    if not (0.0 <= val_frac < 1.0):
        raise ValueError(f"--val-frac must be in [0, 1), got {val_frac}")
    order = list(range(len(items)))
    random.Random(seed * 999983 + 7).shuffle(order)
    n_val = min(int(round(len(items) * val_frac)) if val_frac > 0 else 0, max(0, len(items) - 1)) if len(items) > 1 else 0
    val_idx = set(order[:n_val])
    return [items[i] for i in range(len(items)) if i not in val_idx], [items[i] for i in range(len(items)) if i in val_idx]

def epoch_order(n: int, seed: int, epoch: int) -> List[int]:
    idx = list(range(n)); random.Random(seed * 1000003 + epoch).shuffle(idx); return idx

def iter_sampler_steps(n: int, seed: int, epochs: int, eff_batch: int, start_epoch: int = 0, start_pos: int = 0) -> Iterator[Tuple[int, int, List[int]]]:
    for ep in range(start_epoch, epochs):
        order, pos = epoch_order(n, seed, ep), (start_pos if ep == start_epoch else 0)
        while pos < n:
            end = min(n, pos + eff_batch)
            yield ep, end, order[pos:end]; pos = end

def pack_micro_batches(examples: Sequence[Dict[str, Any]], tokens_per_micro: int) -> List[List[Dict[str, Any]]]:
    micros, cur = [], []
    for ex in sorted(examples, key=lambda e: len(e["input_ids"])):
        if cur and len(ex["input_ids"]) * (len(cur) + 1) > tokens_per_micro:
            micros.append(cur); cur = [ex]
        else:
            cur.append(ex)
    return micros + ([cur] if cur else [])

def count_supervised(labels: Sequence[int]) -> int:
    return sum(1 for v in labels[1:] if v != -100)

def pad_micro_batch(batch: Sequence[Dict[str, Any]], pad_id: int, device: Any = None):
    import torch
    w = max(len(ex["input_ids"]) for ex in batch)
    ids = [list(ex["input_ids"]) + [pad_id] * (w - len(ex["input_ids"])) for ex in batch]
    mask = [[1] * len(ex["input_ids"]) + [0] * (w - len(ex["input_ids"])) for ex in batch]
    lbl = [list(ex["labels"]) + [-100] * (w - len(ex["input_ids"])) for ex in batch]
    return torch.tensor(ids, dtype=torch.long, device=device), torch.tensor(mask, dtype=torch.long, device=device), torch.tensor(lbl, dtype=torch.long, device=device)

def _unwrap_backbone_and_head(model: Any) -> Tuple[Any, Any]:
    base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    inner = getattr(base, "model", None)
    if inner is not None and getattr(inner, "language_model", None) is not None:
        backbone = inner.language_model
    elif inner is not None:
        backbone = inner
    elif getattr(base, "backbone", None) is not None:
        backbone = base.backbone
    elif getattr(base, "transformer", None) is not None:
        backbone = base.transformer
    else:
        raise RuntimeError(f"Cannot locate language model backbone on {type(base).__name__}")
    lm_head = getattr(base, "lm_head", None)
    if lm_head is None and callable(getattr(base, "get_output_embeddings", None)):
        lm_head = base.get_output_embeddings()
    if lm_head is None:
        raise RuntimeError(f"Cannot locate lm_head on {type(base).__name__}")
    return backbone, lm_head

def chunked_supervised_ce(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    chunk_size: int = LM_HEAD_CHUNK_SIZE,
    per_example: bool = False,
) -> Any:
    """Run backbone, select supervised positions only, and compute chunked fp32 CE."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    backbone, lm_head = _unwrap_backbone_and_head(model)
    out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    row_idx, pos_idx = (shift_labels != -100).nonzero(as_tuple=True)
    n_sup = int(row_idx.numel())
    if n_sup == 0:
        if per_example:
            return torch.zeros(input_ids.size(0), device=hidden.device, dtype=torch.float32)
        return torch.zeros((), device=hidden.device, dtype=torch.float32)

    h_sup = shift_hidden[row_idx, pos_idx]
    t_sup = shift_labels[row_idx, pos_idx]
    lm_params = lm_head.parameters() if callable(getattr(lm_head, "parameters", None)) else ()
    lm_head_req_grad = any(p.requires_grad for p in lm_params)
    use_ckpt = torch.is_grad_enabled() and (h_sup.requires_grad or lm_head_req_grad)

    def _chunk_sum(h_c: Any, t_c: Any) -> Any:
        return F.cross_entropy(lm_head(h_c).float(), t_c, reduction="sum")

    def _chunk_tok(h_c: Any, t_c: Any) -> Any:
        return F.cross_entropy(lm_head(h_c).float(), t_c, reduction="none")

    if per_example:
        ex_sums = torch.zeros(input_ids.size(0), device=hidden.device, dtype=torch.float32)
        for start in range(0, n_sup, chunk_size):
            end = min(n_sup, start + chunk_size)
            h_c, t_c, r_c = h_sup[start:end], t_sup[start:end], row_idx[start:end]
            tok_l = checkpoint(_chunk_tok, h_c, t_c, use_reentrant=False) if use_ckpt else _chunk_tok(h_c, t_c)
            ex_sums = ex_sums.scatter_add(0, r_c, tok_l)
        return ex_sums

    total: Any = None
    for start in range(0, n_sup, chunk_size):
        end = min(n_sup, start + chunk_size)
        h_c, t_c = h_sup[start:end], t_sup[start:end]
        chunk_l = checkpoint(_chunk_sum, h_c, t_c, use_reentrant=False) if use_ckpt else _chunk_sum(h_c, t_c)
        total = chunk_l if total is None else total + chunk_l
    return total

def lr_at_step(step: int, total_steps: int, peak_lr: float, warmup_frac: float = 0.05, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return peak_lr
    warmup = min(total_steps - 1, max(1, int(round(warmup_frac * total_steps)))) if warmup_frac > 0 else 0
    if warmup > 0 and step < warmup:
        return peak_lr * (step / warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - 1 - warmup)))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))

def build_param_groups(model: Any, weight_decay: float = 0.01) -> List[Dict[str, Any]]:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if (p.ndim < 2 or "bias" in name.lower() or "norm" in name.lower()) else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]

def find_lora_target_modules(model, leaves=families.FAMILIES["qwen3_5"]["lora"]) -> List[str]:
    import torch.nn as nn
    # Attention, convolution and MLP projections named per family in families.py,
    # explicitly excluding vision tower (visual.*) and MTP head (mtp.*).
    proj_names = set(leaves)
    matched, counts = [], collections.Counter()
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or ".visual." in name or name.startswith(("visual.", "mtp.")) or ".mtp." in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in proj_names:
            matched.append(name); counts[leaf] += 1
    if not matched:
        raise RuntimeError("No LoRA target linear modules matched in language model backbone")
    print(f"LoRA target modules ({len(matched)} total): {dict(sorted(counts.items()))}")
    return matched

def check_fast_kernels() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for mod, dist in (("causal_conv1d", "causal-conv1d"), ("fla", "flash-linear-attention")):
        try:
            m = __import__(mod)
        except ImportError as exc:
            raise RuntimeError(f"--require-fast failed: cannot import '{mod}' ({dist}): {exc}") from exc
        ver = getattr(m, "__version__", None)
        if ver is None:
            try: ver = importlib.metadata.version(dist)
            except importlib.metadata.PackageNotFoundError: pass
        versions[mod] = ver
    print(f"[fast-kernels] causal_conv1d={versions['causal_conv1d']} fla={versions['fla']}")
    return versions

def _autocast_ctx(device: Any, use_bf16: Any):
    """use_bf16: True for bf16, False for none, or the torch dtype to use instead (train_pref's fp16)."""
    import torch
    dtype = torch.bfloat16 if use_bf16 is True else use_bf16
    return torch.amp.autocast("cuda", dtype=dtype) if (dtype and str(device).startswith("cuda")) else nullcontext()

def check_padding_invariance(model: Any, examples: Sequence[Dict[str, Any]], pad_id: int, device: Any, use_bf16: bool = False, max_rel_diff: float = 0.02, chunk_size: int = LM_HEAD_CHUNK_SIZE) -> List[Dict[str, Any]]:
    import torch
    pick = sorted(examples, key=lambda e: len(e["input_ids"]))
    if len(pick) > 4:
        pick = [pick[0], pick[len(pick) // 3], pick[(2 * len(pick)) // 3], pick[-1]]
    was_train, results = model.training, []
    model.eval()
    with torch.no_grad(), _autocast_ctx(device, use_bf16):
        solos = [float(chunked_supervised_ce(model, x, m, y, chunk_size=chunk_size).item()) / count_supervised(ex["labels"])
                 for ex in pick for x, m, y in [pad_micro_batch([ex], pad_id, device)]]
        xb, mb, yb = pad_micro_batch(pick, pad_id, device)
        for i, ex in enumerate(pick):
            n = len(ex["input_ids"])
            assert mb[i].sum() == n and mb[i, :n].all() and (yb[i, n:] == -100).all(), "padding is not masked"
        ex_sums = chunked_supervised_ce(model, xb, mb, yb, chunk_size=chunk_size, per_example=True)
        for i, ex in enumerate(pick):
            p_loss = float(ex_sums[i].item()) / count_supervised(ex["labels"])
            rel = abs(p_loss - solos[i]) / max(abs(solos[i]), 1e-8)
            # bf16 rounding is an absolute error that averages out over tokens, so a pure percentage fails on easy (low-loss) or one-token answers.
            tol = max(max_rel_diff * max(abs(solos[i]), 1.0), 0.25 / math.sqrt(count_supervised(ex["labels"])))
            results.append({"id": ex.get("id", i), "len": len(ex["input_ids"]), "solo_loss": solos[i], "padded_loss": p_loss, "rel_diff": rel, "tol": tol})
            print(f"[pad-check] id={ex.get('id', i)} len={len(ex['input_ids'])} solo={solos[i]:.6f} padded={p_loss:.6f} rel_diff={rel:.4%} diff={abs(p_loss - solos[i]):.4f} tol={tol:.4f}")
    if was_train:
        model.train()
    bad = [r for r in results if not (math.isfinite(r["solo_loss"]) and abs(r["padded_loss"] - r["solo_loss"]) <= r["tol"])]
    if bad:
        raise RuntimeError(f"Padding invariance check failed (difference above tol): {bad}")
    return results

def eval_loss(model: Any, examples: Sequence[Dict[str, Any]], pad_id: int, tokens_per_micro: int, device: Any, use_bf16: bool, chunk_size: int = LM_HEAD_CHUNK_SIZE) -> Optional[float]:
    if not examples:
        return None
    import torch
    was_train, total_loss, total_sup = model.training, 0.0, 0
    model.eval()
    with torch.no_grad(), _autocast_ctx(device, use_bf16):
        for mb in pack_micro_batches(examples, tokens_per_micro):
            x, m, y = pad_micro_batch(mb, pad_id, device)
            lv = float(chunked_supervised_ce(model, x, m, y, chunk_size=chunk_size).item())
            if not math.isfinite(lv):
                raise RuntimeError(f"Non-finite validation loss: {lv}")
            total_loss += lv; total_sup += sum(count_supervised(ex["labels"]) for ex in mb)
    if was_train:
        model.train()
    return total_loss / total_sup

def forward_backward_batch(model: Any, batch: Sequence[Dict[str, Any]], pad_id: int, tokens_per_micro: int, device: Any, use_bf16: bool, chunk_size: int = LM_HEAD_CHUNK_SIZE) -> Tuple[float, int, int]:
    total_sup = sum(count_supervised(ex["labels"]) for ex in batch)
    if total_sup <= 0:
        raise RuntimeError("Effective batch has zero supervised tokens")
    total_toks, loss_sum_val = sum(len(ex["input_ids"]) for ex in batch), 0.0
    for mb in pack_micro_batches(batch, tokens_per_micro):
        x, m, y = pad_micro_batch(mb, pad_id, device)
        with _autocast_ctx(device, use_bf16):
            mb_loss = chunked_supervised_ce(model, x, m, y, chunk_size=chunk_size)
            scaled = mb_loss / total_sup
        lv = float(mb_loss.detach().item())
        if not math.isfinite(lv):
            raise RuntimeError(f"Non-finite loss detected: {lv}")
        scaled.backward(); loss_sum_val += lv
    return loss_sum_val / total_sup, total_sup, total_toks

def _capture_rng_state() -> Tuple[Any, Any, Any]:
    import torch
    return random.getstate(), torch.get_rng_state(), (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

def _restore_rng_state(py_rng: Any, torch_rng: Any, cuda_rng: Any) -> None:
    import torch
    random.setstate(py_rng)
    torch.set_rng_state(torch_rng)
    if cuda_rng is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_rng)

def run_step_with_oom_retry(
    model: Any,
    optimizer: Any,
    trainable: Sequence[Any],
    batch: Sequence[Dict[str, Any]],
    step_i: int,
    pad_id: int,
    tokens_per_micro: int,
    oom_halved: bool,
    device: Any,
    use_bf16: bool,
    oom_cls: Any,
    chunk_size: int = LM_HEAD_CHUNK_SIZE,
    *, backward_fn=None, metrics=None, scaler=None,
) -> Tuple[float, int, int, int, bool]:
    import torch
    py_rng, torch_rng, cuda_rng = _capture_rng_state()
    lv = sn = tn = None
    for redo in range(17):  # only the fp16 scaler ever goes round a second time
        for attempt in range(2):
            optimizer.zero_grad(set_to_none=True)
            try:
                lv, sn, tn = (backward_fn or forward_backward_batch)(model, batch, pad_id, tokens_per_micro, device, use_bf16, chunk_size=chunk_size)
                break
            except oom_cls as exc:
                optimizer.zero_grad(set_to_none=True); gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if oom_halved or attempt == 1 or tokens_per_micro <= 1:
                    raise RuntimeError(f"OOM during forward/backward at step {step_i} (tokens_per_micro={tokens_per_micro}); aborting") from exc
                tokens_per_micro, oom_halved = max(1, tokens_per_micro // 2), True
                _restore_rng_state(py_rng, torch_rng, cuda_rng)
                print(f"[oom] step={step_i} halved tokens_per_micro to {tokens_per_micro}, restored RNG state, and retrying forward/backward")
        if lv is None or sn is None or tn is None:
            raise RuntimeError(f"Forward/backward failed without result at step {step_i}")
        if scaler is not None:
            scaler.unscale_(optimizer)
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        if math.isfinite(gn) or scaler is None or redo == 16:
            break
        # fp16 overflow: halve the scale and redo the same batch, so no training data is skipped.
        scaler.update()
        _restore_rng_state(py_rng, torch_rng, cuda_rng)
    if metrics is not None:
        metrics["grad_norm"] = gn
        if scaler is not None:
            metrics["overflow_retries"] = redo
    if not math.isfinite(gn):
        raise RuntimeError(f"Non-finite gradient norm at step {step_i}: {gn}")
    try:
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
    except oom_cls as exc:
        optimizer.zero_grad(set_to_none=True); gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(f"OOM inside optimizer.step at step {step_i}; aborting without retry to prevent partial update") from exc
    return lv, sn, tn, tokens_per_micro, oom_halved

def configure_gradient_checkpointing(model: Any, method: str, enabled: bool) -> None:
    if not enabled:
        return
    if callable(getattr(model, "gradient_checkpointing_enable", None)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        backbone, _ = _unwrap_backbone_and_head(model)
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if method == "lora" and callable(getattr(model, "enable_input_require_grads", None)):
        model.enable_input_require_grads()
    print("[grad-ckpt] enabled (use_reentrant=False)")

def atomic_save_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as fh:
        torch.save(state, fh); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)

def _capture_weights(model: Any, method: str) -> Dict[str, Any]:
    items = ((k, v) for k, v in model.named_parameters() if v.requires_grad) if method == "lora" else model.state_dict().items()
    return {k: v.detach().cpu().clone() for k, v in items}

def _restore_weights(model: Any, weights: Dict[str, Any], method: str) -> None:
    if method != "lora":
        model.load_state_dict(weights, strict=True); return
    params = dict(model.named_parameters())
    want = {k for k, v in params.items() if v.requires_grad}
    if set(weights) != want:
        raise RuntimeError(f"Resume checkpoint does not match the trainable LoRA params: {sorted(set(weights) ^ want)[:5]}")
    for k, v in weights.items():
        params[k].data.copy_(v.to(params[k].device, dtype=params[k].dtype))

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True); p.add_argument("--data-sha256", required=True)
    p.add_argument("--protected", type=Path, nargs="+", required=True)
    p.add_argument("--method", choices=("lora", "full"), default="lora")
    for name, typ, dflt in (("--rank", int, 16), ("--alpha", int, None), ("--dropout", float, 0.0), ("--lr", float, None),
        ("--epochs", int, 1), ("--max-steps", int, None), ("--eff-batch", int, 16), ("--tokens-per-micro", int, 16384),
        ("--max-len", int, DEFAULT_MAX_LEN), ("--seed", int, 1), ("--warmup-frac", float, 0.05),
        ("--val-frac", float, 0.02), ("--bench", int, 0), ("--save-minutes", float, 10.0), ("--out", Path, None)):
        p.add_argument(name, type=typ, default=dflt)
    p.add_argument("--source-sampling", choices=("none",), default="none")
    p.add_argument("--model", default=MODEL_ID); p.add_argument("--revision"); p.add_argument("--device", default="cuda")
    p.add_argument("--trust-remote-code", action="store_true", help="allow model code outside the pinned revision; read it first")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--require-fast", action=argparse.BooleanOptionalAction, default=True)
    return p

def _config_hash(args: argparse.Namespace, data_sha: str, total_steps: int) -> str:
    keys = {k: getattr(args, k) for k in ("method", "rank", "alpha", "dropout", "lr", "epochs", "max_steps", "eff_batch", "max_len", "seed", "warmup_frac", "val_frac", "source_sampling")}
    keys["total_steps"] = int(total_steps)
    keys["data_sha256"] = data_sha
    return hashlib.sha256(json.dumps(keys, sort_keys=True).encode("utf-8")).hexdigest()

def verify_checkpoint_compat(ck: Dict[str, Any], cfg_hash: str, method: str, max_steps: Optional[int], total_steps: int) -> None:
    if ck.get("cfg_hash") != cfg_hash:
        raise RuntimeError("Resume checkpoint config hash mismatch")
    if ck.get("max_steps") != max_steps:
        raise RuntimeError(f"Resume checkpoint max_steps mismatch: checkpoint={ck.get('max_steps')}, requested={max_steps}")
    if ck.get("total_steps") != int(total_steps):
        raise RuntimeError(f"Resume checkpoint total_steps mismatch: checkpoint={ck.get('total_steps')}, requested={total_steps}")
    if ck.get("method") != method:
        raise RuntimeError(f"Resume checkpoint method mismatch: checkpoint={ck.get('method')}, requested={method}")

def prepare_output_dir(out_dir: Path, method: str, resume: bool) -> Path:
    ckpt_path = out_dir / "checkpoint.pt"
    if not resume:
        if out_dir.exists():
            if not out_dir.is_dir():
                raise RuntimeError(f"--out path exists and is not a directory: {out_dir}")
            if any(out_dir.iterdir()):
                raise RuntimeError(f"Refusing fresh run into non-empty --out directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        return ckpt_path
    if not out_dir.is_dir():
        raise RuntimeError(f"--resume requires an existing --out directory: {out_dir}")
    if not ckpt_path.is_file():
        raise RuntimeError(f"--resume checkpoint not found: {ckpt_path}")
    has_lora = any((out_dir / n).exists() for n in _LORA_ARTIFACTS)
    has_full = any((out_dir / n).exists() for n in _FULL_ARTIFACTS)
    if method == "full" and has_lora:
        raise RuntimeError(f"Refusing --resume with --method full: {out_dir} contains LoRA adapter artifacts")
    if method == "lora" and has_full:
        raise RuntimeError(f"Refusing --resume with --method lora: {out_dir} contains full-model artifacts")
    manifest_path = out_dir / "train_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed train_manifest.json in {out_dir}: {exc}") from exc
        m_method = manifest.get("args", {}).get("method") if isinstance(manifest, dict) else None
        if m_method is not None and m_method != method:
            raise RuntimeError(f"Refusing --resume with --method {method}: existing train_manifest.json is for method {m_method}")
    return ckpt_path

def manifest_base(args, model_id, revision, data_sha, prot_meta, fast_vers, peft_ver):
    import torch, transformers
    return {
        "args": {k: str(v) if isinstance(v, Path) else ([str(x) for x in v] if isinstance(v, list) else v) for k, v in vars(args).items()},
        "model_id": model_id, "model_revision": revision, "data_sha256": data_sha, "protected": prot_meta,
        "versions": {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0), "transformers": transformers.__version__, "peft": peft_ver, "causal_conv1d": fast_vers["causal_conv1d"], "fla": fast_vers["fla"]},
    }

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.alpha = 2 * args.rank if args.alpha is None else args.alpha
    args.lr = (1e-4 if args.method == "lora" else 2e-5) if args.lr is None else args.lr
    if not args.bench and args.out is None: raise RuntimeError("--out is required unless --bench is set")
    if min(args.epochs, args.eff_batch, args.tokens_per_micro, args.max_len) < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise RuntimeError("Invalid non-positive step/batch/length argument")
    _, family, args.revision = families.resolve(args.model, args.revision, args.trust_remote_code)
    fast_vers = check_fast_kernels() if args.require_fast and family["fast"] else {"causal_conv1d": None, "fla": None}
    data_sha = verify_data_sha256(args.data, args.data_sha256)
    prot_ids, prot_hashes, prot_meta = load_protected_sets(args.protected)
    raw_rows = read_jsonl(args.data)
    for idx, r in enumerate(raw_rows):
        if any(k not in r for k in REQUIRED_ROW_KEYS):
            raise RuntimeError(f"{args.data} row {idx}: missing keys {[k for k in REQUIRED_ROW_KEYS if k not in r]}")
    check_protected(raw_rows, prot_ids, prot_hashes)
    ckpt_path: Optional[Path] = prepare_output_dir(args.out, args.method, args.resume) if not args.bench else None

    import torch, transformers
    if args.device == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA is required for training")
    device = torch.device(args.device)
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    tok = families.load_tokenizer(args.model, args.revision, family); tok.padding_side = "right"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    families.check_answers(family, raw_rows, ("solution",))
    examples, dropped = prepare_examples(raw_rows, tok, args.max_len)
    train_ex, val_ex = split_train_val(examples, args.val_frac, args.seed)
    if not train_ex: raise RuntimeError("Training split is empty")
    print(f"[split] train={len(train_ex)} val={len(val_ex)} bare_suffix_len={len(BARE_SUFFIX)}")

    model = families.load_model(args.model, args.revision, family, torch_dtype=(torch.bfloat16 if args.method == "lora" else torch.float32)).to(device)
    model.config.use_cache = False
    peft_ver: Optional[str] = None
    if args.method == "lora":
        import peft
        from peft import LoraConfig, get_peft_model
        peft_ver = getattr(peft, "__version__", None)
        targets = find_lora_target_modules(model, family["lora"]); families.check_targets(family, targets)
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=targets, task_type="CAUSAL_LM", bias="none"))
        for p in model.parameters():
            if p.requires_grad: p.data = p.data.float()
        model.print_trainable_parameters()
    configure_gradient_checkpointing(model, args.method, args.grad_ckpt)

    pad_check = check_padding_invariance(model, train_ex, pad_id, device, use_bf16=True, max_rel_diff=0.02)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(build_param_groups(model, 0.01), lr=args.lr, betas=(0.9, 0.95))
    oom_cls = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
    steps_per_ep = math.ceil(len(train_ex) / args.eff_batch)
    full_steps = steps_per_ep * args.epochs
    total_steps = min(full_steps, args.max_steps) if args.max_steps is not None else full_steps
    tokens_per_micro, oom_halved = args.tokens_per_micro, False
    model.train()

    def run_step(idxs: Sequence[int], step_i: int) -> Tuple[float, int, int]:
        nonlocal tokens_per_micro, oom_halved
        batch = [train_ex[i] for i in idxs]
        lv, sn, tn, tokens_per_micro, oom_halved = run_step_with_oom_retry(
            model, optimizer, trainable, batch, step_i, pad_id, tokens_per_micro, oom_halved, device, True, oom_cls
        )
        return lv, sn, tn

    if args.bench > 0:
        stream = list(iter_sampler_steps(len(train_ex), args.seed, math.ceil((args.bench + 3) / steps_per_ep), args.eff_batch))
        for i in range(3): run_step(stream[i][2], i)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0, ex_n, sup_n, tok_n = time.perf_counter(), 0, 0, 0
        for i in range(3, 3 + args.bench):
            _lv, sn, tn = run_step(stream[i][2], i); ex_n += len(stream[i][2]); sup_n += sn; tok_n += tn
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        print(f"[bench] steps={args.bench} dt={dt:.2f}s ex/s={ex_n/dt:.2f} sup_tok/s={sup_n/dt:.1f} tok/s={tok_n/dt:.1f} peak_vram_gb={torch.cuda.max_memory_allocated()/(1024**3):.2f} proj_full_s={(dt/args.bench)*full_steps:.1f} (full_steps={full_steps})")
        return 0

    out_dir: Path = args.out
    assert ckpt_path is not None
    cfg_hash = _config_hash(args, data_sha, total_steps)
    step = start_epoch = start_pos = sup_total = ex_total = 0
    elapsed_prev, loss_hist, val_hist = 0.0, [], []
    if args.resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        verify_checkpoint_compat(ck, cfg_hash, args.method, args.max_steps, total_steps)
        _restore_weights(model, ck["weights"], args.method); optimizer.load_state_dict(ck["optimizer"])
        step, start_epoch, start_pos = int(ck["step"]), int(ck["epoch"]), int(ck["pos"])
        sup_total, ex_total, elapsed_prev = int(ck["supervised_tokens"]), int(ck["examples_seen"]), float(ck["elapsed_s"])
        loss_hist, val_hist = list(ck["loss_history"]), list(ck["val_losses"])
        tokens_per_micro, oom_halved = int(ck["tokens_per_micro"]), bool(ck["oom_halved"])
        _restore_rng_state(ck["py_rng"], ck["torch_rng"], ck.get("cuda_rng"))
        print(f"[resume] step={step} epoch={start_epoch} pos={start_pos} tokens_per_micro={tokens_per_micro}")

    t_start, last_save_t = time.perf_counter(), time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    if step == 0 and val_ex:
        vl = eval_loss(model, val_ex, pad_id, tokens_per_micro, device, True)
        val_hist.append({"step": 0, "loss": vl}); print(f"[val] step=0 loss={vl:.6f}")
    val_every, last_val_step = max(1, total_steps // 10), (val_hist[-1]["step"] if val_hist else -1)
    for ep, pos_after, idxs in iter_sampler_steps(len(train_ex), args.seed, args.epochs, args.eff_batch, start_epoch, start_pos):
        if step >= total_steps: break
        cur_lr = lr_at_step(step, total_steps, args.lr, args.warmup_frac, 0.1)
        for pg in optimizer.param_groups: pg["lr"] = cur_lr
        lv, sn, _tn = run_step(idxs, step)
        step += 1; sup_total += sn; ex_total += len(idxs); loss_hist.append({"step": step, "loss": lv, "lr": cur_lr})
        if step == 1 or step % max(1, total_steps // 20) == 0 or step == total_steps:
            print(f"[train] step={step}/{total_steps} loss={lv:.6f} lr={cur_lr:.2e} sup_tok={sn}")
        if val_ex and step % val_every == 0 and step != total_steps:
            vl = eval_loss(model, val_ex, pad_id, tokens_per_micro, device, True)
            val_hist.append({"step": step, "loss": vl}); last_val_step = step; print(f"[val] step={step} loss={vl:.6f}")
        if args.save_minutes > 0 and (time.monotonic() - last_save_t) >= args.save_minutes * 60.0:
            py_rng, torch_rng, cuda_rng = _capture_rng_state()
            atomic_save_checkpoint(ckpt_path, {"cfg_hash": cfg_hash, "method": args.method, "max_steps": args.max_steps, "total_steps": total_steps, "step": step, "epoch": ep, "pos": pos_after, "supervised_tokens": sup_total, "examples_seen": ex_total, "loss_history": loss_hist, "val_losses": val_hist, "tokens_per_micro": tokens_per_micro, "oom_halved": oom_halved, "elapsed_s": elapsed_prev + (time.perf_counter() - t_start), "py_rng": py_rng, "torch_rng": torch_rng, "cuda_rng": cuda_rng, "weights": _capture_weights(model, args.method), "optimizer": optimizer.state_dict()})
            last_save_t = time.monotonic(); print(f"[ckpt] saved step={step} epoch={ep} pos={pos_after} -> {ckpt_path}")

    if val_ex and last_val_step != step:
        vl = eval_loss(model, val_ex, pad_id, tokens_per_micro, device, True)
        val_hist.append({"step": step, "loss": vl}); print(f"[val] step={step} loss={vl:.6f}")
    total_s, peak_bytes = elapsed_prev + (time.perf_counter() - t_start), int(torch.cuda.max_memory_allocated())
    if args.method == "lora":
        model.save_pretrained(out_dir)
    else:
        model.config.use_cache = True; tok.padding_side = "left"; model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    manifest = {
        **manifest_base(args, args.model, args.revision, data_sha, prot_meta, fast_vers, peft_ver),
        "rows_total": len(raw_rows), "rows_used": len(examples), "rows_dropped_over_len": dropped,
        "rows_train": len(train_ex), "rows_val": len(val_ex), "steps": step, "total_steps_planned": total_steps,
        "supervised_tokens": sup_total, "seconds": total_s, "peak_vram_bytes": peak_bytes, "peak_vram_gb": peak_bytes / (1024 ** 3),
        "first_train_loss": loss_hist[0]["loss"] if loss_hist else None, "last_train_loss": loss_hist[-1]["loss"] if loss_hist else None,
        "first_val_loss": val_hist[0]["loss"] if val_hist else None, "last_val_loss": val_hist[-1]["loss"] if val_hist else None,
        "val_losses": val_hist, "oom_halved": oom_halved, "final_tokens_per_micro": tokens_per_micro, "padding_check": pad_check,
    }
    atomic_write_json(out_dir / "train_manifest.json", manifest)
    print(f"[done] saved {args.method} output and train_manifest.json to {out_dir}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
