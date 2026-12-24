"""Single-GPU LoRA preference training for the model families in families.py. Run --selftest offline."""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import families
import train_sft as sft

MODEL = "Qwen/Qwen3.5-2B"
CHUNK = 256


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selftest", action="store_true")
    required = "--selftest" not in argv
    p.add_argument("--data", type=Path, required=required)
    p.add_argument("--data-sha256", required=required)
    p.add_argument("--protected", type=Path, nargs="+", required=required)
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", help="default: the pin in families.py")
    p.add_argument("--trust-remote-code", action="store_true", help="allow model code outside the pinned revision; read it first")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16",
                   help="base weights and arithmetic; adapters stay fp32. fp16 is for GPUs without bf16 (T4)")
    for name, default in dict(beta=.1, nll_weight=1., lr=5e-5, epochs=1, pairs_per_step=8,
                              max_len=6144, lora_r=16, lora_alpha=32, dropout=0., seed=1, bench=0).items():
        p.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    a = p.parse_args(argv)
    if not (a.selftest or a.bench or a.out) or (a.resume and a.bench):
        p.error("training requires --out, and --bench cannot resume")
    if (min(a.epochs, a.pairs_per_step, a.max_len, a.lora_r, a.lora_alpha) < 1 or a.bench < 0
            or not 0 <= a.dropout < 1 or not 0 < a.lr < math.inf
            or not 0 < a.beta < math.inf or not 0 <= a.nll_weight < math.inf):
        p.error("invalid training settings")
    return a


def prepare_pairs(rows, tok, limit):
    pairs = []
    for i, r in enumerate(rows, 1):
        if not isinstance(r, dict) or any(not isinstance(r.get(k), str) or not r[k].strip()
                                          for k in ("id", "question", "chosen", "rejected")):
            raise ValueError(f"row {i} needs nonempty id, question, chosen and rejected strings")
        if r["chosen"].strip() == r["rejected"].strip() or r.get("capped"):
            raise ValueError(f"row {i} has identical answers or a cutoff")
        sides = []
        for key in ("chosen", "rejected"):
            ex, _, _, _ = sft.build_training_example(r["question"], r[key], tok, False, limit)
            if ex is None:
                break
            sft.assert_eos_supervision(ex, tok, label=r["id"])
            ex.update(id=r["id"], tokens=sft.count_supervised(ex["labels"]))
            sides.append(ex)
        if len(sides) == 2:
            if sides[0]["input_ids"] == sides[1]["input_ids"]:
                raise ValueError(f"row {i} has identical token sequences")
            pairs.append(sides)
    if not pairs:
        raise ValueError("no complete pairs within --max-len")
    print(f"[data] kept={len(pairs)} dropped={len(rows)-len(pairs)}")
    return pairs


def logp(model, ex, pad, device, chunk, amp=True):
    tensors = sft.pad_micro_batch([ex], pad, device)
    with sft._autocast_ctx(device, amp):
        return -sft.chunked_supervised_ce(model, *tensors, chunk_size=chunk)


def objective(c, r, ref, tokens, beta, weight):
    import torch
    dc, dr = c - ref[0], r - ref[1]
    margin = dc - dr
    pref = -torch.nn.functional.logsigmoid(beta * margin)
    nll = -c / tokens
    loss = pref + weight * nll
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite preference loss")
    return loss, torch.stack([loss, pref, nll, (margin > 0).float(), margin, dc, dr]).detach()


def backward_pairs(model, batch, pad, budget, device, use_bf16, chunk_size, *, args, metrics, scaler=None):
    import torch
    stats = []
    sup = total = 0
    # One sequence at a time. The retry budget bounds head positions per chunk.
    score = partial(logp, model, pad=pad, device=device, chunk=min(budget, chunk_size), amp=use_bf16)
    for pair, ref in batch:
        state = sft._capture_rng_state() if args.dropout else None
        with torch.no_grad():
            c, r = map(score, pair)
        # Differentiate only the two scalar leaves, then replay the same dropout masks.
        loss, values = objective(c.requires_grad_(), r.requires_grad_(), ref,
                                 pair[0]["tokens"], args.beta, args.nll_weight)
        coefficients = torch.autograd.grad(loss / len(batch), (c, r))
        if state:
            sft._restore_rng_state(*state)
        for ex, coef in zip(pair, coefficients):
            out = score(ex)
            (scaler.scale(out) if scaler else out).backward(coef)
            sup += ex["tokens"]
            total += len(ex["input_ids"])
        stats.append(values)
    means = torch.stack(stats).mean(0).tolist()
    metrics.update(zip("loss pref nll ranked_right margin chosen_delta rejected_delta".split(), means))
    return means[0], sup, total


def check_zero(policy, refs):
    diff = (policy - refs).abs().mean().item()
    print(f"[step 0] mean absolute summed logp difference={diff:.8g}")
    if not diff < .01:
        raise AssertionError("initial policy differs from reference")
    return diff


def schedule(n, a):
    per_epoch = math.ceil(n / a.pairs_per_step)
    steps = a.bench or per_epoch * a.epochs
    batches = sft.iter_sampler_steps(n, a.seed, math.ceil(steps / per_epoch), a.pairs_per_step)
    if a.bench:
        batches = [next(batches) for _ in range(steps)]
        needed = sorted({i for _, _, idx in batches for i in idx})
        return steps, batches, needed
    return steps, batches, range(n)


def train(a):
    digest = sft.verify_data_sha256(a.data, a.data_sha256)
    ids, hashes, protected = sft.load_protected_sets(a.protected)
    rows = sft.read_jsonl(a.data)
    sft.check_protected(rows, ids, hashes)
    import torch, peft

    _, family, a.revision = families.resolve(a.model, a.revision, a.trust_remote_code)
    fast = sft.check_fast_kernels() if family["fast"] else {"causal_conv1d": None, "fla": None}
    device = torch.device(a.device)
    dtype = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)[a.dtype]
    amp = dict(bf16=True, fp16=torch.float16, fp32=False)[a.dtype]
    # fp16 gradients underflow without loss scaling. A batch whose gradient overflows is redone at half the scale.
    scaler = torch.amp.GradScaler(device.type, init_scale=2.**12) if a.dtype == "fp16" else None
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = families.load_tokenizer(a.model, a.revision, family)
    tok.padding_side = "right"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pairs = prepare_pairs(rows, tok, a.max_len)
    families.check_answers(family, rows, ("chosen", "rejected"))
    steps, batches, needed = schedule(len(pairs), a)
    if not a.bench:
        ckpt = sft.prepare_output_dir(a.out, "lora", a.resume)
        cache = a.out / "reference.pt"

    base = families.load_model(a.model, a.revision, family, dtype=dtype).to(device)
    base.config.use_cache = False
    targets = sft.find_lora_target_modules(base, family["lora"])
    families.check_targets(family, targets)
    model = peft.get_peft_model(base, peft.LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha,
        lora_dropout=a.dropout, target_modules=targets, task_type="CAUSAL_LM", bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    sft.configure_gradient_checkpointing(model, "lora", True)
    padding = sft.check_padding_invariance(model, pairs[needed[0]], pad, device, amp, chunk_size=CHUNK)
    model.train()
    opt = torch.optim.AdamW(sft.build_param_groups(model), lr=a.lr, betas=(.9, .95))
    manifest = sft.manifest_base(a, a.model, a.revision, digest, protected, fast, peft.__version__)
    manifest["args"].update(method="lora", grad_ckpt=True, head_chunk=CHUNK,
                            warmup_frac=.05, min_lr_ratio=.1, clip_norm=1., save_seconds=600,
                            optimizer="AdamW", betas=[.9, .95], weight_decay=.01)
    manifest["targets"] = targets
    manifest["scripts"] = {p.name: sft.sha256_file(p) for p in
                           (Path(__file__), Path(sft.__file__), Path(families.__file__),
                            Path(sft.__file__).with_name("prepare_openmath.py"))}
    config = dict(manifest, args=dict(manifest["args"], resume=False, out=None),
                  # a resumed run may save elsewhere, on a host with another kernel
                  versions={k: v for k, v in manifest["versions"].items() if k != "platform"})
    cfg = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    common = dict(cfg_hash=cfg, data_sha256=digest, method="lora", total_steps=steps, max_steps=None)

    def scores(indices):
        values = []
        with torch.no_grad():
            for i in indices:
                values.append(torch.stack([logp(model, ex, pad, device, CHUNK, amp) for ex in pairs[i]]))
                if len(values) % 100 == 0:
                    print(f"[reference] {len(values)}/{len(indices)}", flush=True)
        return torch.stack(values).cpu()

    step = seen = tokens = retries = 0
    budget, halved, elapsed = CHUNK, False, 0.
    if a.resume:
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        sft.verify_checkpoint_compat(ck, cfg, "lora", None, steps)
        if ck["ref_sha"] != sft.sha256_file(cache):
            raise RuntimeError("reference cache hash mismatch")
        refs = torch.load(cache, map_location="cpu", weights_only=True)["logp"]
        sft._restore_weights(model, ck["weights"], "lora")
        opt.load_state_dict(ck["optimizer"])
        step, seen, tokens, elapsed = ck["step"], ck["seen"], ck["tokens"], ck["seconds"]
        if scaler:
            scaler.load_state_dict(ck["scaler"])
            retries = ck["overflow_retries"]
        budget, halved, zero = ck["budget"], ck["halved"], ck["zero"]
        batches = sft.iter_sampler_steps(len(pairs), a.seed, a.epochs, a.pairs_per_step, ck["epoch"], ck["pos"])
        sft._restore_rng_state(*ck["rng"])
        del ck
    else:
        with model.disable_adapter():
            refs = scores(needed)
        if not torch.isfinite(refs).all():
            raise FloatingPointError("non-finite reference")
        probe = needed[:8]
        zero = check_zero(scores(probe), refs[:len(probe)])
        if not a.bench:
            sft.atomic_save_checkpoint(cache, dict(common, logp=refs))
    ref_by_index = dict(zip(needed, refs, strict=True))
    ref_sha = None if a.bench else sft.sha256_file(cache)
    torch.cuda.synchronize()
    start = last = time.monotonic()

    def save(epoch, pos):
        sft.atomic_save_checkpoint(ckpt, dict(common, ref_sha=ref_sha, step=step, epoch=epoch,
            pos=pos, seen=seen, tokens=tokens, seconds=elapsed+time.monotonic()-start,
            budget=budget, halved=halved, zero=zero, rng=sft._capture_rng_state(),
            weights=sft._capture_weights(model, "lora"), optimizer=opt.state_dict(),
            **(dict(scaler=scaler.state_dict(), overflow_retries=retries) if scaler else {})))

    if not a.bench and not a.resume:
        save(0, 0)
    run_tokens = 0
    metrics = {}
    backward = partial(backward_pairs, args=a, metrics=metrics, scaler=scaler)
    for epoch, pos, idx in batches:
        lr = sft.lr_at_step(step, steps, a.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        batch = [(pairs[i], ref_by_index[i]) for i in idx]
        _, sup, count, budget, halved = sft.run_step_with_oom_retry(
            model, opt, params, batch, step, pad, budget, halved, device, amp,
            torch.cuda.OutOfMemoryError, CHUNK, backward_fn=backward, metrics=metrics, scaler=scaler)
        retries += metrics.get("overflow_retries", 0)
        step += 1
        seen += len(idx)
        tokens += sup
        run_tokens += count
        if step == 1 or step % 5 == 0 or step == steps:
            torch.cuda.synchronize()
            print("[bench]" if a.bench else "[train]", json.dumps(dict(metrics, step=step, lr=lr,
                  tokens_per_second=run_tokens/(time.monotonic()-start),
                  peak_GiB=torch.cuda.max_memory_allocated()/2**30)), flush=True)
        if not a.bench and (step == steps or time.monotonic() - last >= 600):
            save(epoch, pos)
            last = time.monotonic()
    if a.bench:
        return
    if not all(torch.isfinite(p).all() for p in params):
        raise FloatingPointError("non-finite adapter weights; no adapter saved")
    model.save_pretrained(a.out)
    manifest.update(common, rows_total=len(rows), rows_used=len(pairs), steps=step, pairs_seen=seen,
        supervised_tokens=tokens, reference_sha256=ref_sha, initial_mae=zero, padding_check=padding,
        seconds=elapsed+time.monotonic()-start, peak_vram_bytes=torch.cuda.max_memory_allocated(),
        oom_halved=halved, final_chunk=budget, artifacts={p.name:sft.sha256_file(p) for p in a.out.glob("adapter*")},
        **({"skipped_steps": 0, "overflow_retries": retries} if scaler else {}))
    sft.atomic_write_json(a.out / "train_manifest.json", manifest)


def selftest():
    from types import SimpleNamespace
    import torch
    from torch import nn

    torch.manual_seed(7)
    embed, head = nn.Embedding(13, 6), nn.Linear(6, 13)
    down, up = nn.Linear(6, 2), nn.Linear(2, 6, bias=False)
    nn.init.zeros_(up.weight)
    drop = nn.Dropout(0.)
    enabled = False

    def backbone(input_ids, attention_mask, use_cache):
        h = embed(input_ids).cumsum(1)
        return (h + up(down(drop(h))) if enabled else h,)

    model = SimpleNamespace(model=backbone, lm_head=head)
    pair = [dict(input_ids=[1, 2] + t, labels=[-100, -100] + t, tokens=len(t))
            for t in ([3, 4, 5], [6, 7])]
    score = lambda ex: logp(model, ex, 0, "cpu", 2)
    with torch.no_grad():
        ref = torch.stack(list(map(score, pair)))
        enabled = True
        check_zero(torch.stack(list(map(score, pair))), ref)
        padded = -sft.chunked_supervised_ce(model, *sft.pad_micro_batch(pair, 0), 2, True)
        torch.testing.assert_close(padded, ref)
        up.weight.normal_(std=.1)

    def plain(ex):
        ids, mask, labels = sft.pad_micro_batch([ex], 0)
        logits = head(backbone(ids, mask, False)[0])[:, :-1]
        return -nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten(), reduction="sum")

    params = list(down.parameters()) + list(up.parameters())
    args = SimpleNamespace(beta=.23, nll_weight=.7, dropout=0.)
    batch = [(pair, ref), (pair[::-1], ref.flip(0))]
    for drop.p in (0., .2):
        args.dropout = drop.p
        state = sft._capture_rng_state()
        expected = actual = 0.
        for sides, base in batch:
            c, r = map(plain, sides)
            expected += (-torch.log(torch.sigmoid(.23 * (c - base[0] - r + base[1])))
                         - .7 * c / sides[0]["tokens"]) / len(batch)
        grads = torch.autograd.grad(expected, params)
        sft._restore_rng_state(*state)
        for sides, base in batch:
            actual += objective(*map(score, sides), base, sides[0]["tokens"], .23, .7)[0] / len(batch)
        torch.testing.assert_close(actual, expected)
        for g, want in zip(torch.autograd.grad(actual, params), grads):
            torch.testing.assert_close(g, want)
        sft._restore_rng_state(*state)
        lv, _, _ = backward_pairs(model, batch, 0, 2, "cpu", False, 2, args=args, metrics={})
        torch.testing.assert_close(torch.tensor(lv), expected)
        for p, want in zip(params, grads):
            torch.testing.assert_close(p.grad, want)
            p.grad = None
    print("selftest passed")


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    if args.selftest:
        selftest()
    else:
        train(args)
