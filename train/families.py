"""What differs between model families, read by train_sft.py and train_pref.py."""
from __future__ import annotations

from pathlib import Path

# Hugging Face commits read on 2026-12-22. Any other repository needs --revision.
REVISIONS = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "HuggingFaceSwarms/SmolSwarm-9B": "55ca9d12254c77e106da4db89efb69212258b451",
    "LiquidAI/LFM3-1.7B": "f72dfe953f534820b0cbbbff63b003fd2d43ced5",
    "Nanbeige/Nanbeige4.3-3B": "2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12",
    "openbmb/MiniCPM5-15B-A2.5B": "060a32668a2363f99451509bac436c103e7c5268",
}

# Keyed by config.json "model_type". Both trainers train with thinking off.
#   lora    leaf names of the nn.Linear layers that get adapters
#   mark    what the chat template writes after "assistant\n" when thinking is off
#   end     token that closes an assistant turn; None keeps the tokenizer's own eos
#   fast    needs the causal_conv1d and flash-linear-attention kernels
#   remote  runs model code from the model repository (read it before changing the pinned revision)
#   checks  stop on a wrong mark, a missing adapter layer or weight (off for Qwen3.5: that path trained P2)
FAMILIES = {
    "qwen3_5": dict(
        loader="AutoModelForImageTextToText", fast=True, remote=False, checks=False,
        end=None, mark="<think>\n\n</think>\n\n",
        lora=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
              "out_proj", "gate_proj", "up_proj", "down_proj")),
    # Liquid's own TRL recipe. in_proj/out_proj are the convolution (and attention output), w1-w3 the MLP.
    "lfm3": dict(
        loader="AutoModelForCausalLM", fast=False, remote=False, checks=True,
        end="<|im_end|>", mark="<think></think>",
        lora=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3")),
    # The 22 layers run twice, so each adapter acts twice. Its tokenizer puts a space in front of any text it
    # encodes on its own, which would put a wrong first token on every training target.
    "nanbeige": dict(
        loader="AutoModelForCausalLM", fast=False, remote=True, checks=True,
        end="<|im_end|>", mark="<think>\n\n</think>\n\n", tokenizer=dict(add_prefix_space=False),
        lora=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")),
    # Native code calls the query layer q_gate_proj (the maker's "q_proj" list would miss it). The 160 routed
    # experts are two 3-D tensors per layer, not nn.Linear; they stay frozen. The tokenizer's eos is </s>.
    "minicpm5_moe": dict(
        loader="AutoModelForCausalLM", fast=False, remote=False, checks=True,
        end="<|im_end|>", mark="<think>\n\n</think>\n\n",
        lora=("q_gate_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")),
}


def resolve(model_id, revision=None, trust=False):
    """(family name, settings, revision). Reads config.json only, so no repository code runs here.

    model_type is only a claim in the repository, so it must not be what allows its code to run: that needs
    the exact pinned (read) revision, or trust=True from --trust-remote-code."""
    from transformers import PreTrainedConfig
    if revision is None and not Path(model_id).is_dir():
        revision = REVISIONS.get(model_id)
        if revision is None:
            raise ValueError(f"no pinned revision for {model_id}; pass --revision")
    kind = PreTrainedConfig.get_config_dict(model_id, revision=revision)[0].get("model_type")
    if kind not in FAMILIES:
        raise ValueError(f"model_type {kind!r} has no entry in families.py")
    pinned = not Path(model_id).is_dir() and model_id in REVISIONS and revision == REVISIONS[model_id]
    if FAMILIES[kind]["remote"] and not (pinned or trust):
        raise ValueError(f"{model_id} would run its own model code, and this is not the pinned revision; "
                         "read that code, then pass --trust-remote-code")
    return kind, FAMILIES[kind], revision


def _remote(row):
    return {"trust_remote_code": True} if row["remote"] else {}


def load_tokenizer(model_id, revision, row):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, **_remote(row), **row.get("tokenizer", {}))
    if row["end"]:
        if tok.convert_tokens_to_ids(row["end"]) in (None, tok.unk_token_id):
            raise RuntimeError(f"tokenizer has no {row['end']} token")
        tok.eos_token = row["end"]  # training targets must close the turn the way the template does
    if row["checks"]:
        prompt = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        if not prompt.endswith("assistant\n" + row["mark"]):
            raise RuntimeError(f"chat template changed: the prompt ends {prompt[-60:]!r}")

        def ids(text):
            return tok(text, add_special_tokens=False)["input_ids"]
        # The trainers encode the prompt and the answer separately; generation sees them as one text.
        if ids(prompt + "It is") != ids(prompt) + ids("It is"):
            raise RuntimeError("an answer encoded on its own differs from the same answer after the prompt")
    return tok


def load_model(model_id, revision, row, **kwargs):
    import torch
    import transformers
    cls = getattr(transformers, row["loader"])
    if not row["checks"]:
        return cls.from_pretrained(model_id, revision=revision, **kwargs)
    config = transformers.AutoConfig.from_pretrained(model_id, revision=revision, **_remote(row))
    half = []
    # LFM3 rotates only half of each full-attention head. transformers 5.24.1 and 5.25.1 ignore that setting
    # under rope_type "default" and rotate everything, without a warning; "proportional" honours it and equals
    # the repository's own code bit for bit.
    for name, rope in (getattr(config, "rope_parameters", None) or {}).items():
        if config.model_type == "lfm3" and isinstance(rope, dict) and rope.get("partial_rotary_factor", 1) != 1:
            rope["rope_type"] = "proportional"
            half.append((f"{name}_inv_freq", rope["partial_rotary_factor"]))
    model, info = cls.from_pretrained(model_id, revision=revision, config=config, output_loading_info=True,
                                      **_remote(row), **kwargs)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"weights missing {sorted(info['missing_keys'])[:5]} "
                           f"or wrong shape {sorted(info['mismatched_keys'])[:5]}")
    if info["unexpected_keys"]:
        print(f"[load] unused weights in the checkpoint: {sorted(info['unexpected_keys'])[:8]}")
    # transformers 5 builds on the meta device; a computed buffer that custom code does not rebuild stays garbage.
    buffers = dict(model.named_buffers())
    for name, buf in buffers.items():
        if name.endswith("inv_freq") and not (torch.isfinite(buf).all() and abs(float(buf.flatten()[0]) - 1) < 1e-6):
            raise RuntimeError(f"rotary buffer {name} was not rebuilt: {buf.flatten()[:4].tolist()}")
    for suffix, factor in half:
        hits = [buf for name, buf in buffers.items() if name.endswith(suffix)]
        if not hits or any(int((b != 0).sum()) != int(b.numel() * factor) for b in hits):
            raise RuntimeError(f"partial rotary not applied to {suffix}")
    return model


def check_targets(row, targets):
    absent = set(row["lora"]) - {t.rsplit(".", 1)[-1] for t in targets}
    if absent and row["checks"]:
        raise RuntimeError(f"no layer named {sorted(absent)}: adapters would silently miss part of the model")


def check_answers(row, rows, keys):
    """Thinking is off, so the prompt already holds a closed think block and an answer must not add one."""
    if row["checks"]:
        for r in rows:
            if any("<think>" in r[k] or "</think>" in r[k] for k in keys):
                raise ValueError(f"row {r.get('id')}: an answer contains a think mark but thinking is off")
