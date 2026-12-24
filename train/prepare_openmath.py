#!/usr/bin/env python3
"""Deterministic CPU data-preparation pipeline for E3 (OpenMathInstruct-2).

Reads a pinned revision of nvidia/OpenMathInstruct-2 (streaming in live mode, or
via --input-jsonl for offline fixture tests), retains ONLY original GSM8K/MATH
problems, joins canonical questions against pinned official training references,
independently extracts and normalizes the solution's final numeric answer,
checks reasoning/formatting/control-token invariants, grades with the exact
project grader (and cross-checks exported rows with `swarmh grade`), applies the
trainer's exact chat formatting / tokenizer / EOS supervision with a hard 2,048
total-token cap (no truncation), enforces fail-closed decontamination against
dev200 + reconstructed confirmation holdout + frozen dev-fresh (ID, canonical
hash, and contiguous 13-word n-gram), deduplicates questions and solutions
(preferring concise valid solutions), writes compatible `{id, question, solution}`
subsets plus an authoritative expanded-pool manifest and a 30-example reasoning
audit sample.

Never modifies existing files or overwrites historical artifacts under
colab/ckpt/ or eval/.

Live streaming example (run later on a machine with HF access and Qwen tokenizer):
    python3 colab/prepare_openmath.py \\
      --openmath-revision <40-hex-commit-sha> \\
      --openmath-split train_1M \\
      --dev-fresh path/to/dev_fresh.jsonl \\
      --out-dir colab/data/openmath_e3
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants (copied verbatim from colab/build_train_notebook.py / harness/src)
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "openmath_e3_v1"

BARE_SUFFIX = (
    "\n\nWork it out, then end your reply with one final line exactly like "
    "`ANSWER: <number>` (number only, no units, no commas; a fraction a/b is allowed)."
)

DEFAULT_OPENMATH_REPO = "nvidia/OpenMathInstruct-2"
DEFAULT_OPENMATH_SPLIT = "train"
DEFAULT_GSM8K_REPO = "openai/gsm8k"
DEFAULT_GSM8K_CONFIG = "main"
DEFAULT_GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
DEFAULT_MATH_REPO = "EleutherAI/hendrycks_math"
DEFAULT_MATH_REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
DEFAULT_MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
DEFAULT_MODEL_REV = "2fc06364715b967f1860aea9cf38778875588b17"

DEFAULT_MAX_SEQ_LEN = 2048
DEFAULT_MIN_REASONING_CHARS = 40
DEFAULT_MIN_REASONING_WORDS = 8
DEFAULT_REL_TOL = 0.005
DEFAULT_NGRAM_SIZE = 13
DEFAULT_SUBSET_SIZES = (1000, 5000, 10000, 25000, 50000)
DEFAULT_AUDIT_N = 30
DEFAULT_SEED = 20261221
REQUIRED_CONFIRM_N = 1000
REQUIRED_DEV200_N = 200
FROZEN_DEV200_SHA256 = "e6526c94692d2b1e9e5890080a91a182dbf3dd38039e6db91af57fdc0a125495"
# Independently frozen dev-fresh binding. Remains unset until dev-fresh is
# created and frozen in its own manifest; production validation fails closed
# whenever no independently frozen binding is pinned here.
FROZEN_DEV_FRESH_SHA256: Optional[str] = None
FROZEN_DEV_FRESH_N: Optional[int] = None
FROZEN_DEV_FRESH_MANIFEST_SHA256: Optional[str] = None

ALLOWED_ORIGINAL_SOURCES = frozenset({"gsm8k", "math"})
AUGMENTED_SOURCES = frozenset({"augmented_gsm8k", "augmented_math"})

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact constants from harness/src/rational.rs & colab/build_train_notebook.py
ABS_FLOOR = 1e-9
I128_MIN = -(1 << 127)
I128_MAX = (1 << 127) - 1
U128_MAX = (1 << 128) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1
U64_MAX = (1 << 64) - 1

_COMPLETE_ANSWER_LINE_RE = re.compile(
    r"^[ \t]*ANSWER:[ \t]*(-?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[1-9][0-9]*))[ \t]*\r?$"
)

# Superset of _CHAT_CONTROL_TOKENS from build_train_notebook.py (adds Llama-3.1
# tokens that can appear in OpenMathInstruct-2 generated solutions).
_CHAT_CONTROL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|begin_of_text|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
)

_LATEX_SPACE_RE = re.compile(r"\\(?:!|,|;|:| |quad|qquad|left|right|displaystyle)\b|\\[!,:; ]")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")
_WS_RE = re.compile(r"\s+")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROTECTED_OUTPUT_DIRS = (
    (_REPO_ROOT / "colab" / "ckpt").resolve(),
    (_REPO_ROOT / "eval").resolve(),
)


# ---------------------------------------------------------------------------
# Hashing & IO helpers
# ---------------------------------------------------------------------------
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path}:{ln_no}: malformed JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise RuntimeError(f"{path}:{ln_no}: expected JSON object")
            rows.append(obj)
    return rows


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    lines = [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    atomic_write_bytes(path, data)
    return sha256_bytes(data)


def check_safe_out_dir(out_dir: Path, overwrite: bool) -> None:
    resolved = out_dir.resolve()
    for protected in _PROTECTED_OUTPUT_DIRS:
        if resolved == protected or protected in resolved.parents:
            raise RuntimeError(f"Refusing to write inside protected directory: {out_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise RuntimeError(f"--out-dir exists and is not a directory: {out_dir}")
    if out_dir.exists() and not overwrite:
        existing = list(out_dir.iterdir())
        if existing:
            raise RuntimeError(
                f"--out-dir is not empty ({len(existing)} item(s)): {out_dir}. "
                "Use a fresh directory or pass --overwrite."
            )


# ---------------------------------------------------------------------------
# Exact canonicalization & n-gram hashing
# ---------------------------------------------------------------------------
def canon_text(s: str) -> str:
    s = s.lower()
    s = _LATEX_SPACE_RE.sub(" ", s)
    s = _NON_ALNUM_SPACE_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def canon_hash(s: str) -> str:
    return sha256_bytes(canon_text(s).encode("utf-8"))


def word_ngram_hashes(text: str, n: int = DEFAULT_NGRAM_SIZE) -> Set[str]:
    """Return SHA-256 hashes of normalized contiguous n-word grams.

    Questions with fewer than `n` normalized words return an empty set and are
    protected via exact canonical-hash matching.
    """
    if n <= 0:
        raise ValueError(f"ngram size must be positive, got {n}")
    words = canon_text(text).split()
    if len(words) < n:
        return set()
    return {
        sha256_bytes(" ".join(words[i:i + n]).encode("utf-8"))
        for i in range(len(words) - n + 1)
    }


# ---------------------------------------------------------------------------
# Exact project grader port (colab/build_train_notebook.py / harness/src)
# ---------------------------------------------------------------------------
def _prompt_has_open_think(prompt_text: str) -> bool:
    return prompt_text.rfind("<think>") > prompt_text.rfind("</think>")


def _strip_think_blocks(raw: str) -> str:
    open_tag = "<think>"
    close_tag = "</think>"
    out: List[str] = []
    rest = raw
    while True:
        start = rest.find(open_tag)
        if start < 0:
            out.append(rest)
            break
        out.append(rest[:start])
        after_open = rest[start + len(open_tag):]
        end = after_open.find(close_tag)
        if end < 0:
            return "".join(out)
        rest = after_open[end + len(close_tag):]
    return "".join(out)


def _trim_wrap(s: str) -> str:
    start = 0
    end = len(s)
    while start < end and (s[start].isspace() or s[start] in ("*", "`")):
        start += 1
    while end > start and (s[end - 1].isspace() or s[end - 1] in ("*", "`")):
        end -= 1
    return s[start:end]


def _rust_lines(s: str) -> List[str]:
    if not s:
        return []
    parts = s.split("\n")
    if parts and parts[-1] == "":
        parts.pop()
    return [p[:-1] if p.endswith("\r") else p for p in parts]


def extract_answer_str(raw: str) -> Optional[str]:
    cleaned = _strip_think_blocks(raw)
    exact: Optional[str] = None
    any_case: Optional[str] = None  # "Answer: 3" counts only when no line has "ANSWER:"
    for line in _rust_lines(cleaned):
        trimmed = _trim_wrap(line)
        if trimmed[:7].isascii() and trimmed[:7].upper() == "ANSWER:":
            v = _trim_wrap(trimmed[7:])
            if v.endswith("."):
                v = v[:-1]
            v = _trim_wrap(v)
            if trimmed.startswith("ANSWER:"):
                exact = v
            else:
                any_case = v
    return exact if exact is not None else any_case


class _ParseErr(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _signed_rational_from_u128(negative: bool, u_num: int, u_den: int) -> Tuple[int, int]:
    if u_den == 0:
        raise _ParseErr("division by zero")
    if u_num == 0:
        return (0, 1)
    if u_den > I128_MAX:
        raise _ParseErr("overflow")
    if negative:
        max_neg = I128_MAX + 1
        if u_num == max_neg:
            num = I128_MIN
        elif u_num <= I128_MAX:
            num = -u_num
        else:
            raise _ParseErr("overflow")
    else:
        if u_num > I128_MAX:
            raise _ParseErr("overflow")
        num = u_num
    return (num, u_den)


def _checked_div_rational(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    anum, aden = a
    bnum, bden = b
    if bnum == 0:
        raise _ParseErr("division by zero")
    if anum == 0:
        return (0, 1)
    negative = (anum < 0) ^ (bnum < 0)
    n1 = abs(anum)
    d1 = abs(aden)
    n2 = abs(bden)
    d2 = abs(bnum)
    g1 = math.gcd(n1, d2)
    n1 //= g1
    d2 //= g1
    g2 = math.gcd(n2, d1)
    n2 //= g2
    d1 //= g2
    u_num = n1 * n2
    u_den = d1 * d2
    if u_num > U128_MAX or u_den > U128_MAX:
        raise _ParseErr("overflow")
    return _signed_rational_from_u128(negative, u_num, u_den)


def _scan_number_token(s: str) -> int:
    i = 0
    n = len(s)
    if i < n and s[i] in ("+", "-"):
        i += 1
    mantissa_start = i
    while i < n and (_is_ascii_digit(s[i]) or s[i] in (",", ".")):
        i += 1
    if i == mantissa_start:
        return 0
    if i < n and s[i] in ("e", "E"):
        i += 1
        if i < n and s[i] in ("+", "-"):
            i += 1
        while i < n and _is_ascii_digit(s[i]):
            i += 1
    return i


def _valid_int_part(int_part: str) -> bool:
    if not int_part:
        return False
    if "," not in int_part:
        return all(_is_ascii_digit(c) for c in int_part)
    groups = int_part.split(",")
    first = groups[0]
    if not first or len(first) > 3 or not all(_is_ascii_digit(c) for c in first):
        return False
    if first.startswith("0"):
        return False
    if len(groups) < 2:
        return False
    for g in groups[1:]:
        if len(g) != 3 or not all(_is_ascii_digit(c) for c in g):
            return False
    return True


def _parse_single_number(s: str) -> Tuple[int, int]:
    if not s:
        raise _ParseErr("invalid number")
    if s.startswith("-"):
        negative = True
        body = s[1:]
    elif s.startswith("+"):
        negative = False
        body = s[1:]
    else:
        negative = False
        body = s
    if not body:
        raise _ParseErr("invalid number")

    e_pos = -1
    for idx, ch in enumerate(body):
        if ch in ("e", "E"):
            e_pos = idx
            break
    if e_pos >= 0:
        mantissa = body[:e_pos]
        exp_opt: Optional[str] = body[e_pos + 1:]
    else:
        mantissa = body
        exp_opt = None
    if not mantissa:
        raise _ParseErr("invalid number")

    if "." in mantissa:
        int_part, frac_part = mantissa.split(".", 1)
        if not frac_part or not all(_is_ascii_digit(c) for c in frac_part):
            raise _ParseErr("invalid number")
    else:
        int_part = mantissa
        frac_part = ""

    if not _valid_int_part(int_part):
        raise _ParseErr("invalid number")

    exp_err: Optional[_ParseErr] = None
    exp = 0
    if exp_opt is not None:
        if not exp_opt:
            raise _ParseErr("invalid number")
        if exp_opt.startswith("-"):
            exp_neg = True
            exp_digits = exp_opt[1:]
        elif exp_opt.startswith("+"):
            exp_neg = False
            exp_digits = exp_opt[1:]
        else:
            exp_neg = False
            exp_digits = exp_opt
        if not exp_digits or not all(_is_ascii_digit(c) for c in exp_digits):
            raise _ParseErr("invalid number")
        trimmed_exp = exp_digits.lstrip("0")
        if not trimmed_exp:
            exp = 0
        else:
            try:
                mag = int(trimmed_exp)
                if mag > I64_MAX:
                    exp_err = _ParseErr("overflow")
                else:
                    exp = -mag if exp_neg else mag
            except ValueError:
                exp_err = _ParseErr("overflow")

    digits = int_part.replace(",", "") + frac_part
    first_nz = -1
    for idx, ch in enumerate(digits):
        if ch != "0":
            first_nz = idx
            break
    if first_nz < 0:
        return (0, 1)
    if exp_err is not None:
        raise exp_err

    last_nz = len(digits) - 1
    trimmed_zeros = 0
    while last_nz > first_nz and digits[last_nz] == "0":
        last_nz -= 1
        trimmed_zeros += 1

    sig = digits[first_nz:last_nz + 1]
    u_num = 0
    for ch in sig:
        u_num = u_num * 10 + (ord(ch) - 48)
        if u_num > U128_MAX:
            raise _ParseErr("overflow")

    total_exp = exp - len(frac_part) + trimmed_zeros
    if total_exp < I128_MIN or total_exp > I128_MAX:
        raise _ParseErr("overflow")

    if total_exp >= 0:
        for _ in range(total_exp):
            u_num *= 10
            if u_num > U128_MAX:
                raise _ParseErr("overflow")
        return _signed_rational_from_u128(negative, u_num, 1)
    else:
        pow2 = -total_exp
        pow5 = pow2
        while pow2 > 0 and (u_num % 2 == 0):
            u_num //= 2
            pow2 -= 1
        while pow5 > 0 and (u_num % 5 == 0):
            u_num //= 5
            pow5 -= 1
        u_den = 1
        for _ in range(pow2):
            u_den *= 2
            if u_den > U128_MAX:
                raise _ParseErr("overflow")
        for _ in range(pow5):
            u_den *= 5
            if u_den > U128_MAX:
                raise _ParseErr("overflow")
        return _signed_rational_from_u128(negative, u_num, u_den)


def parse_rational(input_str: str) -> Tuple[int, int]:
    s = input_str.strip()
    if not s:
        raise _ParseErr("invalid number")
    end1 = _scan_number_token(s)
    if end1 == 0:
        raise _ParseErr("invalid number")
    first_str = s[:end1]
    rest = s[end1:]
    if not rest:
        return _parse_single_number(first_str)
    rest_trimmed = rest.lstrip()
    if rest_trimmed.startswith("/"):
        rhs = rest_trimmed[1:].lstrip()
        if not rhs:
            _parse_single_number(first_str)
            raise _ParseErr("invalid number")
        end2 = _scan_number_token(rhs)
        if end2 == 0:
            _parse_single_number(first_str)
            raise _ParseErr("invalid number")
        lhs = _parse_single_number(first_str)
        if rhs[end2:] != "":
            raise _ParseErr("trailing text")
        den = _parse_single_number(rhs[:end2])
        return _checked_div_rational(lhs, den)
    _parse_single_number(first_str)
    raise _ParseErr("trailing text")


def _number_to_exact_i128(n: Any) -> int:
    if isinstance(n, bool):
        raise ValueError(f"want `{n}` is boolean")
    if isinstance(n, int):
        if I128_MIN <= n <= I128_MAX:
            return n
        raise ValueError(f"want `{n}` out of i128 range")
    s = repr(float(n))
    r = parse_rational(s)
    if r[1] != 1:
        raise ValueError(f"want `{s}` is not an exact integer")
    return r[0]


def _infer_kind(want: Any) -> str:
    if isinstance(want, bool):
        raise ValueError("want cannot be bool")
    if isinstance(want, int) and I64_MIN <= want <= U64_MAX:
        return "int"
    f = float(want)
    if not math.isfinite(f):
        raise ValueError(f"want `{want}` is not finite")
    return "int" if f == math.trunc(f) else "real"


def _rational_to_json_number(r: Tuple[int, int]) -> Any:
    num, den = r
    if den == 1 and I64_MIN <= num <= U64_MAX:
        return int(num)
    try:
        f = float(num) / float(den)
    except OverflowError:
        return None
    if not math.isfinite(f):
        return None
    return f


def grade_record(rec: Dict[str, Any], rel_tol: float = DEFAULT_REL_TOL) -> Dict[str, Any]:
    if not math.isfinite(rel_tol) or rel_tol < 0.0:
        raise ValueError(f"invalid rel_tol: {rel_tol}")
    want = rec["want"]
    kind = rec.get("kind") or _infer_kind(want)
    if kind == "int":
        target_int = _number_to_exact_i128(want)
        target_f = None
    elif kind == "real":
        target_f = float(want)
        if not math.isfinite(target_f):
            raise ValueError(f"want `{want}` is not finite")
        target_int = None
    else:
        raise ValueError(f"invalid kind: {kind}")

    ans_str = extract_answer_str(rec.get("raw", ""))
    if ans_str is None:
        return {
            "id": rec["id"],
            "want": want,
            "kind": kind,
            "rel_tol": rel_tol,
            "got": None,
            "pass": False,
            "reason": "no answer",
        }
    try:
        parsed = parse_rational(ans_str)
    except _ParseErr as e:
        return {
            "id": rec["id"],
            "want": want,
            "kind": kind,
            "rel_tol": rel_tol,
            "got": None,
            "pass": False,
            "reason": e.reason,
        }
    got_num = _rational_to_json_number(parsed)
    if got_num is None:
        return {
            "id": rec["id"],
            "want": want,
            "kind": kind,
            "rel_tol": rel_tol,
            "got": None,
            "pass": False,
            "reason": "overflow",
        }
    if kind == "int":
        ok = (parsed[1] == 1 and parsed[0] == target_int)
    else:
        got_f = float(parsed[0]) / float(parsed[1])
        tol = max(rel_tol * abs(target_f), ABS_FLOOR)
        ok = math.isfinite(got_f) and abs(got_f - target_f) <= tol
    return {
        "id": rec["id"],
        "want": want,
        "kind": kind,
        "rel_tol": rel_tol,
        "got": got_num,
        "pass": ok,
        "reason": None if ok else "mismatch",
    }


def verify_grader_fixtures(fixtures_path: Path) -> int:
    count = 0
    mismatches = []
    with fixtures_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            fx = json.loads(line)
            exp = fx["expect"]
            got = grade_record(fx, rel_tol=exp["rel_tol"])
            count += 1
            for key in ("kind", "rel_tol", "got", "pass", "reason"):
                g_val = got[key]
                e_val = exp[key]
                equal = (
                    (type(g_val) is type(e_val) and g_val == e_val)
                    or (
                        isinstance(g_val, (int, float))
                        and isinstance(e_val, (int, float))
                        and not isinstance(g_val, bool)
                        and not isinstance(e_val, bool)
                        and float(g_val) == float(e_val)
                    )
                )
                if not equal:
                    mismatches.append((fx["id"], key, e_val, g_val))
    if mismatches:
        msg = "\n".join(f"  {i}: field={k} expected={e!r} got={g!r}" for i, k, e, g in mismatches[:20])
        raise RuntimeError(f"Grader parity check FAILED ({len(mismatches)} mismatch(es)):\n{msg}")
    return count


def _boxed(sol: str) -> Optional[str]:
    """Exact port of build_train_notebook.py::_boxed (used for official refs)."""
    i = sol.rfind("\\boxed{")
    if i < 0:
        return None
    j = i + 7
    depth = 1
    while j < len(sol) and depth:
        depth += (sol[j] == "{") - (sol[j] == "}")
        j += 1
    if depth != 0:
        return None
    return sol[i + 7:j - 1].strip()


def _numeric_and_str(s: str) -> Optional[Tuple[Any, str, str]]:
    """Exact port of build_train_notebook.py::_numeric_and_str (official refs)."""
    s = s.replace("\\!", "").replace(",", "").replace("\\dfrac", "\\frac").strip("$ ")
    if re.fullmatch(r"-?\d+", s):
        val = int(s)
        return val, "int", str(val)
    m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", s)
    if m and int(m[3]):
        num = int(m[2])
        den = int(m[3])
        val = float(m[1] + m[2]) / den
        return val, "real", f"{m[1]}{num}/{den}"
    if re.fullmatch(r"-?\d*\.\d+", s):
        return float(s), "real", s
    return None


def _check_solution_thinking_integrity(solution: str) -> Optional[str]:
    open_tag = "<think>"
    close_tag = "</think>"
    idx = 0
    while True:
        o = solution.find(open_tag, idx)
        c = solution.find(close_tag, idx)
        if o < 0 and c < 0:
            return None
        if c >= 0 and (o < 0 or c < o):
            return "unmatched </think> tag"
        after_o = o + len(open_tag)
        end_c = solution.find(close_tag, after_o)
        if end_c < 0:
            return "unclosed <think> block"
        if not solution[after_o:end_c].strip():
            return "empty <think> block"
        idx = end_c + len(close_tag)


def _validate_extra_solution_content(solution: str) -> Optional[str]:
    """Exact port of build_train_notebook.py::_validate_extra_solution_content."""
    think_err = _check_solution_thinking_integrity(solution)
    if think_err is not None:
        return think_err
    raw_lines = _rust_lines(solution)
    if not raw_lines:
        return "solution is empty"
    last_raw_line = raw_lines[-1]
    last_match = _COMPLETE_ANSWER_LINE_RE.match(last_raw_line)
    if last_match is None:
        return "solution must end with a valid terminal ANSWER line"
    try:
        terminal_val = parse_rational(last_match.group(1))
    except _ParseErr as exc:
        return f"terminal ANSWER line failed numeric parser: {exc.reason}"

    cleaned = _strip_think_blocks(solution)
    cleaned_lines = _rust_lines(cleaned)
    if not cleaned_lines:
        return "solution has no content outside <think> blocks"

    last_nonempty_idx = -1
    for idx in range(len(cleaned_lines) - 1, -1, -1):
        if cleaned_lines[idx].strip():
            last_nonempty_idx = idx
            break
    if last_nonempty_idx < 0:
        return "solution has no content outside <think> blocks"
    if cleaned_lines[last_nonempty_idx] != last_raw_line:
        return "terminal ANSWER line is missing or obscured outside <think> blocks"

    answer_indices: List[int] = []
    answer_vals: List[Tuple[int, int]] = []
    for idx, line in enumerate(cleaned_lines):
        if _trim_wrap(line).startswith("ANSWER:"):
            answer_indices.append(idx)
            m = _COMPLETE_ANSWER_LINE_RE.match(line)
            if m is None:
                return f"ambiguous/malformed ANSWER line at line {idx + 1}"
            try:
                answer_vals.append(parse_rational(m.group(1)))
            except _ParseErr as exc:
                return f"malformed ANSWER line at line {idx + 1}: {exc.reason}"

    if not answer_indices:
        return "solution lacks a complete valid final ANSWER line"
    if len(answer_indices) > 1:
        if any(v != terminal_val for v in answer_vals):
            return "conflicting ANSWER lines in solution"
        return "ambiguous multiple ANSWER lines in solution"
    if answer_indices[0] != last_nonempty_idx:
        return "trailing non-whitespace content after terminal ANSWER line"

    reasoning_lines = [cleaned_lines[i] for i in range(last_nonempty_idx) if cleaned_lines[i].strip()]
    if not reasoning_lines:
        return "solution has empty reasoning outside the final ANSWER line"
    return None


# ---------------------------------------------------------------------------
# Independent answer extraction & strict numeric normalization
# ---------------------------------------------------------------------------
_WRAP_LATEX_RE = re.compile(r"\\(?:!|,|;|:|quad|qquad|left|right|displaystyle)\b|\\[!,:; ]")
_INT_RE = re.compile(r"^([+-]?)(?:(\d+)|(\d{1,3}(?:,\d{3})+))$")
_DEC_RE = re.compile(r"^([+-]?)(?:(\d+)|(\d{1,3}(?:,\d{3})+))?\.(\d+)$")
_LATEX_FRAC_RE = re.compile(r"^([+-]?)\\frac\{\s*([+-]?\d+)\s*\}\{\s*([+-]?\d+)\s*\}$")
_SLASH_FRAC_RE = re.compile(r"^([+-]?\d+)\s*/\s*([+-]?\d+)$")
_BOXED_CMD_RE = re.compile(r"\\boxed\b")
_TRAILING_ALLOWED_RE = re.compile(r"^(?:\\[\)\]]|[\s$`*\"'.!?])*$")
_CONTRADICTION_CUE_RE = re.compile(
    r"(?i)\b(?:actually|instead|correction|revised?|incorrect|mistake|wrong|oops|wait|however|final\s+answer|answer\s+is)\b"
)
_STRICT_CONTRADICTION_CUE_RE = re.compile(
    r"(?i)\b(?:actually|instead|correction|revised?|incorrect|mistake|wrong|oops|wait|however)\b"
)
_PROSE_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*[+-]?\d+)?)(?![A-Za-z0-9_])"
)
_PROSE_CLAIM_VALUE = (
    r"(?:\\?[\$\(\[\s`\*]*)"
    r"(?P<val>[+-]?(?:\\[dt]?frac\{\s*[+-]?\d+\s*\}\{\s*[+-]?\d+\s*\}|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*[+-]?\d+)?))"
    r"(?=\s*(?:\\[\)\]]|[\s$`*\"'.,;:!?]|$))"
)
_PROSE_ANSWER_CLAIM_RE = re.compile(
    r"(?i)\b(?P<qual>(?:intermediate|partial|preliminary|tentative)\s+)?"
    r"(?:(?:final\s+)?answer|final\s+result)(?:\s+is|\s*[:=])\s*"
    + _PROSE_CLAIM_VALUE
)
_PROSE_RESULT_CLAIM_RE = re.compile(
    r"(?i)\b(?P<qual>(?:intermediate|partial|preliminary|tentative)\s+)?"
    r"(?:final\s+)?result(?:\s+is|\s*[:=])\s*"
    + _PROSE_CLAIM_VALUE
)


def _strip_outer_delims(s: str) -> str:
    s = s.strip()
    changed = True
    while changed:
        changed = False
        if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
            s = s[1:-1].strip()
            changed = True
        elif len(s) >= 4 and s.startswith("\\(") and s.endswith("\\)"):
            s = s[2:-2].strip()
            changed = True
        elif len(s) >= 4 and s.startswith("\\[") and s.endswith("\\]"):
            s = s[2:-2].strip()
            changed = True
        elif len(s) >= 2 and s[0] == "{" and s[-1] == "}":
            # Strip only if the outer braces match each other.
            depth = 0
            wraps = True
            for i, ch in enumerate(s):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps = False
                    break
            if wraps and depth == 0:
                s = s[1:-1].strip()
                changed = True
    return s


def _normalize_fraction(num: int, den: int) -> Optional[str]:
    if den == 0:
        return None
    if num == 0:
        return "0"
    if den < 0:
        num, den = -num, -den
    g = math.gcd(abs(num), den)
    num //= g
    den //= g
    if den == 1:
        cand = str(num)
    else:
        cand = f"{num}/{den}"
    try:
        parse_rational(cand)
    except _ParseErr:
        return None
    if _COMPLETE_ANSWER_LINE_RE.match(f"ANSWER: {cand}") is None:
        return None
    return cand


def _normalize_decimal(sign: str, int_part: str, frac_part: str) -> Optional[str]:
    int_clean = int_part.replace(",", "").lstrip("0") or "0"
    frac_clean = frac_part.rstrip("0")
    if int_clean == "0" and not frac_clean:
        return "0"
    neg = sign == "-"
    if not frac_clean:
        cand = f"-{int_clean}" if neg else int_clean
    else:
        cand = f"-{int_clean}.{frac_clean}" if neg else f"{int_clean}.{frac_clean}"
    try:
        parse_rational(cand)
    except _ParseErr:
        return None
    if _COMPLETE_ANSWER_LINE_RE.match(f"ANSWER: {cand}") is None:
        return None
    return cand


def normalize_numeric_answer(raw_ans: str) -> Tuple[Optional[str], Optional[Tuple[int, int]], Optional[str]]:
    """Strictly normalize a candidate final answer to int/decimal/fraction.

    Returns (normalized_str, rational_pair, error_code).
    `error_code` is None on success, otherwise "unsupported" or "malformed".
    """
    if not isinstance(raw_ans, str):
        return None, None, "malformed"
    s = _strip_outer_delims(raw_ans)
    if not s:
        return None, None, "malformed"
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _WRAP_LATEX_RE.sub("", s)
    s = s.replace("\u2212", "-").strip()
    # Strip a single trailing period only if it does not precede digits.
    if s.endswith(".") and (len(s) == 1 or s[-2] != "."):
        s = s[:-1].strip()
    s = _strip_outer_delims(s)
    if not s:
        return None, None, "malformed"

    # Reject any remaining backslash commands other than \frac{...}{...}
    if "\\" in s:
        if not _LATEX_FRAC_RE.fullmatch(s):
            return None, None, "unsupported"

    # Reject commas used as tuple/list separators (only valid grouping passes regexes below).
    m_int = _INT_RE.fullmatch(s)
    if m_int:
        sign = m_int.group(1)
        raw_digits = (m_int.group(2) or m_int.group(3)).replace(",", "")
        if m_int.group(3) and m_int.group(3).startswith("0"):
            return None, None, "malformed"
        val = int(raw_digits)
        if val == 0:
            norm = "0"
        else:
            norm = f"-{val}" if sign == "-" else str(val)
        try:
            rat = parse_rational(norm)
        except _ParseErr:
            return None, None, "malformed"
        if _COMPLETE_ANSWER_LINE_RE.match(f"ANSWER: {norm}") is None:
            return None, None, "malformed"
        return norm, rat, None

    m_dec = _DEC_RE.fullmatch(s)
    if m_dec:
        sign = m_dec.group(1)
        int_part = m_dec.group(2) or m_dec.group(3) or "0"
        if m_dec.group(3) and m_dec.group(3).startswith("0"):
            return None, None, "malformed"
        frac_part = m_dec.group(4)
        norm = _normalize_decimal(sign, int_part, frac_part)
        if norm is None:
            return None, None, "malformed"
        return norm, parse_rational(norm), None

    m_lfrac = _LATEX_FRAC_RE.fullmatch(s)
    if m_lfrac:
        outer_sign, num_s, den_s = m_lfrac.groups()
        num = int(num_s)
        den = int(den_s)
        if outer_sign == "-":
            num = -num
        norm = _normalize_fraction(num, den)
        if norm is None:
            return None, None, "malformed"
        return norm, parse_rational(norm), None

    m_sfrac = _SLASH_FRAC_RE.fullmatch(s)
    if m_sfrac:
        num = int(m_sfrac.group(1))
        den = int(m_sfrac.group(2))
        norm = _normalize_fraction(num, den)
        if norm is None:
            return None, None, "malformed"
        return norm, parse_rational(norm), None

    return None, None, "unsupported"


def extract_all_boxed_spans(text: str) -> Tuple[List[Tuple[int, int, str]], bool]:
    """Return (list_of_(start, end, boxed_contents), had_malformed_or_unbalanced_boxed)."""
    results: List[Tuple[int, int, str]] = []
    pos = 0
    while True:
        m = _BOXED_CMD_RE.search(text, pos)
        if m is None:
            break
        after = m.end()
        while after < len(text) and text[after].isspace():
            after += 1
        if after >= len(text) or text[after] != "{":
            return results, True
        j = after + 1
        depth = 1
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            return results, True
        results.append((m.start(), j, text[after + 1:j - 1]))
        pos = j
    return results, False


def extract_all_boxed(text: str) -> Tuple[List[str], bool]:
    """Return (list_of_boxed_contents, had_malformed_or_unbalanced_boxed)."""
    spans, bad = extract_all_boxed_spans(text)
    return [content for _, _, content in spans], bad


def extract_and_format_solution(
    raw_solution: str,
    min_reasoning_chars: int = DEFAULT_MIN_REASONING_CHARS,
    min_reasoning_words: int = DEFAULT_MIN_REASONING_WORDS,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Independently extract the solution's final numeric answer and format cleanly.

    Never inserts or replaces an answer with gold. Requires a terminal answer
    signal and rejects contradictory or non-terminal trailing prose.
    Returns (formatted_solution, normalized_answer, rejection_code).
    """
    if not isinstance(raw_solution, str) or not raw_solution.strip():
        return None, None, "rej_empty_or_malformed_row"

    sol = raw_solution.strip()

    for ctrl in _CHAT_CONTROL_TOKENS:
        if ctrl in sol:
            return None, None, "rej_control_token"

    if _check_solution_thinking_integrity(sol) is not None:
        return None, None, "rej_bad_thinking"

    cleaned = _strip_think_blocks(sol)

    # Collect every explicit final-answer signal in the solution outside <think>,
    # preserving character spans so we can enforce terminality.
    extracted: List[Tuple[str, str, Tuple[int, int], int, int]] = []  # (kind, norm, rational, start, end)
    saw_unsupported = False
    saw_malformed = False

    boxed_spans, boxed_bad = extract_all_boxed_spans(cleaned)
    if boxed_bad:
        return None, None, "rej_malformed_answer"
    for b_start, b_end, b_raw in boxed_spans:
        norm, rat, err = normalize_numeric_answer(b_raw)
        if err == "unsupported":
            saw_unsupported = True
        elif err is not None:
            saw_malformed = True
        else:
            extracted.append(("boxed", norm, rat, b_start, b_end))  # type: ignore[arg-type]

    pos = 0
    for raw_line in cleaned.splitlines(keepends=True):
        line_no_eol = raw_line.rstrip("\r\n")
        line_end = pos + len(line_no_eol)
        tw = _trim_wrap(line_no_eol)
        if tw.startswith("ANSWER:"):
            raw_val = _trim_wrap(tw[len("ANSWER:"):])
            norm, rat, err = normalize_numeric_answer(raw_val)
            if err == "unsupported":
                saw_unsupported = True
            elif err is not None:
                saw_malformed = True
            else:
                extracted.append(("answer_line", norm, rat, pos, line_end))  # type: ignore[arg-type]
        elif tw.startswith("####"):
            raw_val = tw[4:].strip()
            norm, rat, err = normalize_numeric_answer(raw_val)
            if err == "unsupported":
                saw_unsupported = True
            elif err is not None:
                saw_malformed = True
            else:
                extracted.append(("hash_line", norm, rat, pos, line_end))  # type: ignore[arg-type]
        pos += len(raw_line)

    if saw_unsupported:
        return None, None, "rej_unsupported_answer"
    if saw_malformed:
        return None, None, "rej_malformed_answer"
    if not extracted:
        return None, None, "rej_no_extractable_answer"

    unique_rationals = {rat for _, _, rat, _, _ in extracted}
    if len(unique_rationals) > 1:
        return None, None, "rej_contradictory_answer"

    expected_rat = next(iter(unique_rationals))

    # Reject explicit final-answer prose claims anywhere outside <think> that
    # disagree with the extracted numeric answer (e.g., "Actually, the final
    # answer is 6"). Intermediate step results (e.g., "The intermediate result
    # is 2. Adding 3 gives \boxed{5}.") are allowed.
    for m_claim in _PROSE_ANSWER_CLAIM_RE.finditer(cleaned):
        if m_claim.group("qual"):
            continue
        _, claim_rat, claim_err = normalize_numeric_answer(m_claim.group("val"))
        if claim_err is None and claim_rat is not None and claim_rat != expected_rat:
            return None, None, "rej_contradictory_answer"

    # Also reject contradictory prose between explicit answer signals (e.g.,
    # "\boxed{5}. Actually, the result is 6.\n\nANSWER: 5"), without rejecting
    # intermediate "result is ..." statements that appear before the first answer.
    sorted_signals = sorted(extracted, key=lambda item: (item[3], item[4]))
    prev_end = sorted_signals[0][4]
    for sig in sorted_signals[1:]:
        curr_start, curr_end = sig[3], sig[4]
        if curr_start > prev_end:
            gap = cleaned[prev_end:curr_start]
            if not _TRAILING_ALLOWED_RE.fullmatch(gap):
                if _STRICT_CONTRADICTION_CUE_RE.search(gap):
                    return None, None, "rej_contradictory_answer"
                for m_res in _PROSE_RESULT_CLAIM_RE.finditer(gap):
                    if m_res.group("qual"):
                        continue
                    _, res_rat, res_err = normalize_numeric_answer(m_res.group("val"))
                    if res_err is None and res_rat is not None and res_rat != expected_rat:
                        return None, None, "rej_contradictory_answer"
        if curr_end > prev_end:
            prev_end = curr_end

    # Require the final explicit answer signal to be terminal (only closing
    # math/markdown delimiters, whitespace, and sentence punctuation may follow).
    last_signal = max(extracted, key=lambda item: (item[4], item[3]))
    final_norm = last_signal[1]
    last_end = last_signal[4]
    trailing = cleaned[last_end:]
    if not _TRAILING_ALLOWED_RE.fullmatch(trailing):
        if _CONTRADICTION_CUE_RE.search(trailing):
            return None, None, "rej_contradictory_answer"
        for m_num in _PROSE_NUM_TOKEN_RE.finditer(trailing):
            _, trail_rat, trail_err = normalize_numeric_answer(m_num.group(1))
            if trail_err is None and trail_rat is not None and trail_rat != expected_rat:
                return None, None, "rej_contradictory_answer"
        return None, None, "rej_nonterminal_answer"

    # Strip existing ANSWER: and #### lines from the raw solution body while
    # preserving any intact <think>...</think> blocks and all reasoning text.
    body_lines = _rust_lines(sol)
    kept_lines: List[str] = []
    in_think = False
    for line in body_lines:
        tw = _trim_wrap(line)
        if not in_think and (tw.startswith("ANSWER:") or tw.startswith("####")):
            continue
        kept_lines.append(line)
        # Track think block boundaries cleanly for line-based stripping.
        pos = 0
        while True:
            if not in_think:
                o = line.find("<think>", pos)
                if o < 0:
                    break
                in_think = True
                pos = o + 7
            else:
                c = line.find("</think>", pos)
                if c < 0:
                    break
                in_think = False
                pos = c + 8

    body = "\n".join(kept_lines).strip()
    body_cleaned = _strip_think_blocks(body).strip()
    word_count = len(body_cleaned.split())
    if len(body_cleaned) < min_reasoning_chars or word_count < min_reasoning_words:
        return None, None, "rej_trivial_reasoning"

    formatted = f"{body}\n\nANSWER: {final_norm}"

    if _validate_extra_solution_content(formatted) is not None:
        return None, None, "rej_solution_format"

    return formatted, final_norm, None


# ---------------------------------------------------------------------------
# Chat formatting, tokenization & EOS supervision (exact notebook port)
# ---------------------------------------------------------------------------
def format_prompt_text(tokenizer, user_content: str, thinking: bool) -> Tuple[str, bool]:
    msgs = [{"role": "user", "content": user_content}]
    try:
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        return rendered, False

    try:
        other = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=not thinking,
        )
    except TypeError:
        return rendered, False

    if not isinstance(rendered, str) or not isinstance(other, str) or rendered == other:
        return rendered, False

    r_open = _prompt_has_open_think(rendered)
    o_open = _prompt_has_open_think(other)
    honoured = (r_open and not o_open) if thinking else ((not r_open) and o_open)
    return rendered, honoured


def build_training_example(
    question: str,
    assistant_text: str,
    tokenizer,
    thinking: bool,
    max_seq_len: int,
) -> Tuple[Optional[Dict[str, List[int]]], int, int, int]:
    """Build exact trainer example without truncation.

    Returns (example_or_none, prompt_tokens, completion_tokens, total_tokens).
    """
    prompt_text, _ = format_prompt_text(tokenizer, question + BARE_SUFFIX, thinking)
    target_text = assistant_text + (tokenizer.eos_token or "")
    p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
    p_len = len(p_ids)
    t_len = len(t_ids)
    total = p_len + t_len
    if not t_ids or total > max_seq_len:
        return None, p_len, t_len, total
    labels = [-100] * p_len + t_ids
    return {"input_ids": p_ids + t_ids, "labels": labels}, p_len, t_len, total


def assert_eos_supervision(example: Dict[str, List[int]], tokenizer, label: str = "example") -> None:
    eos_tok = getattr(tokenizer, "eos_token", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if not eos_tok or not isinstance(eos_id, int) or isinstance(eos_id, bool):
        raise RuntimeError(
            f"Tokenizer lacks usable EOS token/id for {label}: "
            f"eos_token={eos_tok!r} eos_token_id={eos_id!r}"
        )
    inp = example.get("input_ids") or []
    lbl = example.get("labels") or []
    if not inp or len(inp) != len(lbl):
        raise RuntimeError(
            f"Invalid tokenized example lengths for {label}: "
            f"input_ids={len(inp)} labels={len(lbl)}"
        )
    if inp[-1] != eos_id:
        raise RuntimeError(f"Terminal input_ids token is not EOS for {label}: got={inp[-1]} expected={eos_id}")
    if lbl[-1] != eos_id:
        raise RuntimeError(f"Terminal label is not EOS for {label}: got={lbl[-1]} expected={eos_id}")
    first_sup = next((i for i, v in enumerate(lbl) if v != -100), None)
    if first_sup is None or first_sup == 0:
        raise RuntimeError(f"Prompt labels must be masked with -100 for {label} (first_supervised_idx={first_sup})")
    if any(v != -100 for v in lbl[:first_sup]):
        raise RuntimeError(f"Unexpected non-masked prompt label for {label}")


class _MockTokenizer:
    """Deterministic offline tokenizer for Mac fixture tests ONLY (never for GPU runs)."""

    def __init__(self) -> None:
        self.eos_token = "<|im_end|>"
        self.eos_token_id = 151645
        self.pad_token = "<|im_end|>"
        self.pad_token_id = 151645
        self.padding_side = "left"
        self.name_or_path = "mock-offline-tokenizer"

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
            if enable_thinking:
                parts.append("<think>\n")
        return "".join(parts)

    def _encode_one(self, text: str) -> List[int]:
        ids: List[int] = []
        pos = 0
        eos = self.eos_token
        while pos < len(text):
            idx = text.find(eos, pos)
            seg = text[pos:] if idx < 0 else text[pos:idx]
            if seg:
                for tok in re.findall(r"\S+|\n+", seg):
                    digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
                    # Keep non-special token IDs distinct from eos_token_id.
                    tid = 100 + (int.from_bytes(digest, "big") % 100000)
                    if tid == self.eos_token_id:
                        tid += 1
                    ids.append(tid)
            if idx >= 0:
                ids.append(self.eos_token_id)
                pos = idx + len(eos)
            else:
                break
        return ids

    def __call__(self, text: str, add_special_tokens: bool = False) -> Dict[str, List[int]]:
        return {"input_ids": self._encode_one(text)}


def load_real_tokenizer(model_id: str, model_rev: str):
    if not HEX40_RE.fullmatch(model_rev):
        raise RuntimeError(f"Model revision must be a pinned 40-hex commit SHA, got: {model_rev!r}")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "transformers is required for live tokenization. Install it or pass "
            "--allow-mock-tokenizer for offline fixture testing only."
        ) from exc
    tok = AutoTokenizer.from_pretrained(model_id, revision=model_rev, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


# ---------------------------------------------------------------------------
# Reference loading & confirmation reconstruction (fail closed)
# ---------------------------------------------------------------------------
def _parse_gsm8k_train_row(idx: int, row: Dict[str, Any], repo: str, rev: str) -> Optional[Dict[str, Any]]:
    q = row.get("question")
    ans = row.get("answer")
    if not isinstance(q, str) or not q.strip() or not isinstance(ans, str):
        return None
    ans_raw = ans.split("####")[-1].strip().replace(",", "")
    if not re.fullmatch(r"-?\d+", ans_raw):
        return None
    return {
        "id": f"gsm8k-{idx}",
        "question": q,
        "subject": "gsm8k",
        "level": None,
        "kind": "int",
        "want": int(ans_raw),
        "source": "gsm8k",
        "ref_repo": repo,
        "ref_revision": rev,
        "ref_split": "train",
        "canon_hash": canon_hash(q),
    }


def _parse_math_train_row(subj: str, idx: int, row: Dict[str, Any], repo: str, rev: str) -> Optional[Dict[str, Any]]:
    q = row.get("problem")
    sol = row.get("solution")
    if not isinstance(q, str) or not q.strip() or not isinstance(sol, str):
        return None
    if "[asy]" in q:
        return None
    b = _boxed(sol)
    n = _numeric_and_str(b) if b else None
    if n is None:
        return None
    want, kind, _ = n
    return {
        "id": f"math-{subj}-{idx}",
        "question": q,
        "subject": subj,
        "level": row.get("level"),
        "kind": kind,
        "want": want,
        "source": "math",
        "ref_repo": repo,
        "ref_revision": rev,
        "ref_split": "train",
        "canon_hash": canon_hash(q),
    }


def load_reference_index(
    ref_jsonl: Optional[Path],
    gsm8k_repo: str,
    gsm8k_config: str,
    gsm8k_rev: str,
    math_repo: str,
    math_rev: str,
    load_dataset_fn=None,
) -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Set[Tuple[str, str]], Dict[str, Any]]:
    """Build lookup map (source, canon_hash) -> official train reference row.

    Detects ambiguous canonical hashes that map to conflicting (subject, kind, want).
    """
    rows: List[Dict[str, Any]] = []
    if ref_jsonl is not None:
        if not ref_jsonl.is_file():
            raise RuntimeError(f"Missing --ref-jsonl file: {ref_jsonl}")
        raw_rows = read_jsonl(ref_jsonl)
        if not raw_rows:
            raise RuntimeError(f"--ref-jsonl is empty: {ref_jsonl}")
        for r in raw_rows:
            rid = r.get("id")
            q = r.get("question")
            subj = r.get("subject")
            kind = r.get("kind")
            want = r.get("want")
            if not isinstance(rid, str) or not rid.strip():
                raise RuntimeError("ref_jsonl row missing valid 'id'")
            if not isinstance(q, str) or not q.strip():
                raise RuntimeError(f"ref_jsonl row {rid!r} missing valid 'question'")
            if not isinstance(subj, str) or not subj.strip():
                raise RuntimeError(f"ref_jsonl row {rid!r} missing valid 'subject'")
            if kind not in ("int", "real") or isinstance(want, bool) or not isinstance(want, (int, float)):
                raise RuntimeError(f"ref_jsonl row {rid!r} has invalid kind/want")
            source = r.get("source") or ("gsm8k" if subj == "gsm8k" else "math")
            if source not in ALLOWED_ORIGINAL_SOURCES:
                raise RuntimeError(f"ref_jsonl row {rid!r} has invalid source: {source!r}")
            rows.append({
                "id": rid,
                "question": q,
                "subject": subj,
                "level": r.get("level"),
                "kind": kind,
                "want": want,
                "source": source,
                "ref_repo": r.get("ref_repo", "fixture"),
                "ref_revision": r.get("ref_revision", "fixture"),
                "ref_split": r.get("ref_split", "train"),
                "canon_hash": canon_hash(q),
            })
        meta = {
            "mode": "fixture_jsonl",
            "ref_jsonl_sha256": sha256_file(ref_jsonl),
            "ref_rows_loaded": len(rows),
        }
    else:
        for repo, rev in ((gsm8k_repo, gsm8k_rev), (math_repo, math_rev)):
            if not HEX40_RE.fullmatch(rev):
                raise RuntimeError(f"Reference revision for {repo} must be a 40-hex SHA, got {rev!r}")
        if load_dataset_fn is None:
            try:
                from datasets import load_dataset as hf_load_dataset
            except ImportError as exc:
                raise RuntimeError("datasets package required to load official train references") from exc
            load_dataset_fn = hf_load_dataset

        excl_non_numeric = 0
        excl_asy = 0
        ds_g = load_dataset_fn(gsm8k_repo, gsm8k_config, split="train", revision=gsm8k_rev)
        for i, r in enumerate(ds_g):
            parsed = _parse_gsm8k_train_row(i, r, gsm8k_repo, gsm8k_rev)
            if parsed is None:
                excl_non_numeric += 1
            else:
                rows.append(parsed)
        for subj in sorted(DEFAULT_MATH_SUBJECTS):
            ds_m = load_dataset_fn(math_repo, subj, split="train", revision=math_rev)
            for i, r in enumerate(ds_m):
                q = r.get("problem", "")
                if isinstance(q, str) and "[asy]" in q:
                    excl_asy += 1
                    continue
                parsed = _parse_math_train_row(subj, i, r, math_repo, math_rev)
                if parsed is None:
                    excl_non_numeric += 1
                else:
                    rows.append(parsed)
        meta = {
            "mode": "hf_pinned",
            "gsm8k_repo": gsm8k_repo,
            "gsm8k_config": gsm8k_config,
            "gsm8k_revision": gsm8k_rev,
            "math_repo": math_repo,
            "math_revision": math_rev,
            "ref_rows_loaded": len(rows),
            "ref_excl_non_numeric": excl_non_numeric,
            "ref_excl_asy": excl_asy,
        }

    index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    ambiguous: Set[Tuple[str, str]] = set()
    for row in sorted(rows, key=lambda r: r["id"]):
        key = (row["source"], row["canon_hash"])
        if key in ambiguous:
            continue
        if key in index:
            prev = index[key]
            same_ans = (
                prev["subject"] == row["subject"]
                and prev["kind"] == row["kind"]
                and float(prev["want"]) == float(row["want"])
            )
            if not same_ans:
                ambiguous.add(key)
                del index[key]
        else:
            index[key] = row
    meta["unique_ref_keys"] = len(index)
    meta["ambiguous_ref_keys"] = len(ambiguous)
    return index, ambiguous, meta


def _validate_holdout_integrity(
    label: str,
    path: Path,
    rows: Sequence[Dict[str, Any]],
    expected_sha256: Optional[str],
    expected_n: Optional[int],
    allow_fixture: bool,
    frozen_sha256: Optional[str] = None,
    frozen_n: Optional[int] = None,
) -> None:
    if not rows:
        raise RuntimeError(f"{label} holdout is empty: {path}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{label} holdout contains duplicate IDs: {path}")

    if not allow_fixture:
        if frozen_sha256 is not None:
            if expected_sha256 != frozen_sha256:
                raise RuntimeError(
                    f"{label} expected SHA-256 must match frozen digest {frozen_sha256}, "
                    f"got {expected_sha256!r}"
                )
        elif expected_sha256 is None:
            raise RuntimeError(
                f"Production {label} validation requires a frozen 64-hex SHA-256 digest."
            )
        if frozen_n is not None:
            if isinstance(expected_n, bool) or expected_n != frozen_n:
                raise RuntimeError(
                    f"{label} expected count must match frozen count {frozen_n}, "
                    f"got {expected_n!r}"
                )
        elif expected_n is None:
            raise RuntimeError(
                f"Production {label} validation requires an explicit expected row count."
            )

    if expected_sha256 is not None:
        if not isinstance(expected_sha256, str) or not HEX64_RE.fullmatch(expected_sha256):
            raise RuntimeError(
                f"{label} expected SHA-256 must be a 64-char lowercase hex digest, "
                f"got {expected_sha256!r}"
            )
        actual_sha = sha256_file(path)
        if actual_sha != expected_sha256:
            raise RuntimeError(
                f"{label} SHA-256 mismatch: expected={expected_sha256} actual={actual_sha}"
            )

    if expected_n is not None:
        if isinstance(expected_n, bool) or not isinstance(expected_n, int) or expected_n <= 0:
            raise RuntimeError(
                f"{label} expected count must be a positive integer, got {expected_n!r}"
            )
        if len(rows) != expected_n:
            raise RuntimeError(
                f"{label} count mismatch: expected={expected_n} actual={len(rows)}"
            )


def load_dev200_holdout(
    path: Path,
    expected_sha256: Optional[str] = FROZEN_DEV200_SHA256,
    expected_n: Optional[int] = REQUIRED_DEV200_N,
    allow_fixture: bool = False,
) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise RuntimeError(f"Missing required dev200 holdout: {path}")
    rows = read_jsonl(path)
    if not rows:
        raise RuntimeError(f"dev200 holdout is empty: {path}")
    req = {"id", "subject", "kind", "want", "question"}
    for idx, r in enumerate(rows):
        missing = req - set(r.keys())
        if missing:
            raise RuntimeError(f"dev200 row {idx} missing fields: {sorted(missing)}")
        if not isinstance(r["id"], str) or not r["id"].strip():
            raise RuntimeError(f"dev200 row {idx} invalid id")
        if not isinstance(r["question"], str) or not r["question"].strip():
            raise RuntimeError(f"dev200 row {idx} invalid question")
    _validate_holdout_integrity(
        label="dev200",
        path=path,
        rows=rows,
        expected_sha256=expected_sha256,
        expected_n=expected_n,
        allow_fixture=allow_fixture,
        frozen_sha256=FROZEN_DEV200_SHA256,
        frozen_n=REQUIRED_DEV200_N,
    )
    return rows


def _parse_dev_fresh_manifest(
    manifest_path: Path,
    path: Path,
    rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing dev-fresh frozen manifest file: {manifest_path}")
    manifest_sha = sha256_file(manifest_path)
    try:
        obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed dev-fresh manifest {manifest_path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError(f"dev-fresh manifest must be a JSON object: {manifest_path}")

    man_sha = obj.get("sha256")
    if not isinstance(man_sha, str) or not HEX64_RE.fullmatch(man_sha):
        raise RuntimeError(
            f"dev-fresh manifest 'sha256' must be a 64-char lowercase hex digest, got {man_sha!r}"
        )
    actual_sha = sha256_file(path)
    if actual_sha != man_sha:
        raise RuntimeError(
            f"dev-fresh SHA-256 mismatch against manifest: manifest={man_sha} actual={actual_sha}"
        )

    man_n = obj.get("n")
    if isinstance(man_n, bool) or not isinstance(man_n, int) or man_n <= 0:
        raise RuntimeError(
            f"dev-fresh manifest 'n' must be a positive integer, got {man_n!r}"
        )
    if len(rows) != man_n:
        raise RuntimeError(
            f"dev-fresh count mismatch against manifest: manifest={man_n} actual={len(rows)}"
        )

    if "ids" in obj:
        man_ids = obj["ids"]
        if (
            not isinstance(man_ids, list)
            or not man_ids
            or not all(isinstance(x, str) and x.strip() for x in man_ids)
            or len(set(man_ids)) != len(man_ids)
        ):
            raise RuntimeError(f"dev-fresh manifest 'ids' must be a non-empty list of unique strings: {manifest_path}")
        if set(man_ids) != {r["id"] for r in rows}:
            raise RuntimeError(f"dev-fresh IDs do not match manifest: {manifest_path}")

    if "canon_hashes" in obj:
        man_hashes = obj["canon_hashes"]
        if (
            not isinstance(man_hashes, list)
            or not all(isinstance(x, str) and HEX64_RE.fullmatch(x) for x in man_hashes)
            or man_hashes != sorted(set(man_hashes))
        ):
            raise RuntimeError(
                f"dev-fresh manifest 'canon_hashes' must be a sorted unique list of 64-hex digests: {manifest_path}"
            )
        actual_hashes = sorted({canon_hash(r["question"]) for r in rows})
        if actual_hashes != man_hashes:
            raise RuntimeError(f"dev-fresh canon_hashes do not match manifest: {manifest_path}")

    return obj, manifest_sha


def _resolve_frozen_dev_fresh_binding(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    manifest_path: Optional[Path],
    expected_sha256: Optional[str],
    expected_n: Optional[int],
    allow_fixture: bool,
) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Validate dev-fresh against an independently frozen manifest/constants.

    Returns (effective_expected_sha256, effective_expected_n, manifest_sha256).
    """
    manifest_obj: Optional[Dict[str, Any]] = None
    manifest_sha: Optional[str] = None
    if manifest_path is not None:
        manifest_obj, manifest_sha = _parse_dev_fresh_manifest(manifest_path, path, rows)

    if allow_fixture:
        eff_sha = expected_sha256 if expected_sha256 is not None else (manifest_obj["sha256"] if manifest_obj else None)
        eff_n = expected_n if expected_n is not None else (manifest_obj["n"] if manifest_obj else None)
        if manifest_obj is not None:
            if expected_sha256 is not None and expected_sha256 != manifest_obj["sha256"]:
                raise RuntimeError(
                    f"dev-fresh expected SHA-256 ({expected_sha256!r}) does not match "
                    f"manifest sha256 ({manifest_obj['sha256']!r})"
                )
            if expected_n is not None and (isinstance(expected_n, bool) or expected_n != manifest_obj["n"]):
                raise RuntimeError(
                    f"dev-fresh expected count ({expected_n!r}) does not match "
                    f"manifest n ({manifest_obj['n']!r})"
                )
        return eff_sha, eff_n, manifest_sha

    # Production mode: require an independently frozen binding pinned in code
    # (never accept caller-supplied digest/count or an unpinned manifest alone).
    has_frozen_manifest = FROZEN_DEV_FRESH_MANIFEST_SHA256 is not None
    has_frozen_pair = FROZEN_DEV_FRESH_SHA256 is not None and FROZEN_DEV_FRESH_N is not None
    if not (has_frozen_manifest or has_frozen_pair):
        raise RuntimeError(
            "Production dev-fresh validation requires an independently frozen manifest "
            "(FROZEN_DEV_FRESH_MANIFEST_SHA256 or FROZEN_DEV_FRESH_SHA256/FROZEN_DEV_FRESH_N "
            "must be pinned); caller-supplied digest and count alone are rejected."
        )

    if has_frozen_manifest:
        if (
            not isinstance(FROZEN_DEV_FRESH_MANIFEST_SHA256, str)
            or not HEX64_RE.fullmatch(FROZEN_DEV_FRESH_MANIFEST_SHA256)
        ):
            raise RuntimeError(
                f"FROZEN_DEV_FRESH_MANIFEST_SHA256 must be a 64-char lowercase hex digest, "
                f"got {FROZEN_DEV_FRESH_MANIFEST_SHA256!r}"
            )
        if manifest_path is None or manifest_obj is None or manifest_sha is None:
            raise RuntimeError(
                "Production dev-fresh validation requires --dev-fresh-manifest matching "
                f"frozen manifest digest {FROZEN_DEV_FRESH_MANIFEST_SHA256}."
            )
        if manifest_sha != FROZEN_DEV_FRESH_MANIFEST_SHA256:
            raise RuntimeError(
                f"dev-fresh manifest SHA-256 mismatch: "
                f"frozen={FROZEN_DEV_FRESH_MANIFEST_SHA256} actual={manifest_sha}"
            )

    if FROZEN_DEV_FRESH_SHA256 is not None and (
        not isinstance(FROZEN_DEV_FRESH_SHA256, str) or not HEX64_RE.fullmatch(FROZEN_DEV_FRESH_SHA256)
    ):
        raise RuntimeError(
            f"FROZEN_DEV_FRESH_SHA256 must be a 64-char lowercase hex digest, got {FROZEN_DEV_FRESH_SHA256!r}"
        )
    if FROZEN_DEV_FRESH_N is not None and (
        isinstance(FROZEN_DEV_FRESH_N, bool) or not isinstance(FROZEN_DEV_FRESH_N, int) or FROZEN_DEV_FRESH_N <= 0
    ):
        raise RuntimeError(f"FROZEN_DEV_FRESH_N must be a positive integer, got {FROZEN_DEV_FRESH_N!r}")

    if (
        manifest_obj is not None
        and FROZEN_DEV_FRESH_SHA256 is not None
        and manifest_obj["sha256"] != FROZEN_DEV_FRESH_SHA256
    ):
        raise RuntimeError(
            f"dev-fresh manifest sha256 ({manifest_obj['sha256']}) does not match "
            f"frozen digest ({FROZEN_DEV_FRESH_SHA256})"
        )
    if (
        manifest_obj is not None
        and FROZEN_DEV_FRESH_N is not None
        and manifest_obj["n"] != FROZEN_DEV_FRESH_N
    ):
        raise RuntimeError(
            f"dev-fresh manifest n ({manifest_obj['n']}) does not match "
            f"frozen count ({FROZEN_DEV_FRESH_N})"
        )

    frozen_sha: str = (
        FROZEN_DEV_FRESH_SHA256
        if FROZEN_DEV_FRESH_SHA256 is not None
        else manifest_obj["sha256"]  # type: ignore[index]
    )
    frozen_n: int = (
        FROZEN_DEV_FRESH_N
        if FROZEN_DEV_FRESH_N is not None
        else manifest_obj["n"]  # type: ignore[index]
    )
    eff_sha = expected_sha256 if expected_sha256 is not None else frozen_sha
    eff_n = expected_n if expected_n is not None else frozen_n

    _validate_holdout_integrity(
        label="dev-fresh",
        path=path,
        rows=rows,
        expected_sha256=eff_sha,
        expected_n=eff_n,
        allow_fixture=False,
        frozen_sha256=frozen_sha,
        frozen_n=frozen_n,
    )
    return frozen_sha, frozen_n, manifest_sha


def load_dev_fresh_holdout(
    path: Optional[Path],
    expected_sha256: Optional[str] = None,
    expected_n: Optional[int] = None,
    allow_fixture: bool = False,
    manifest_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    if path is None:
        raise RuntimeError(
            "Missing required --dev-fresh holdout path. Fail-closed decontamination "
            "requires frozen dev-fresh."
        )
    if not path.is_file():
        raise RuntimeError(f"Missing required dev-fresh holdout file: {path}")
    rows = read_jsonl(path)
    if not rows:
        raise RuntimeError(f"dev-fresh holdout is empty: {path}")
    for idx, r in enumerate(rows):
        qid = r.get("id")
        q = r.get("question")
        if not isinstance(qid, str) or not qid.strip():
            raise RuntimeError(f"dev-fresh row {idx} missing/empty id")
        if not isinstance(q, str) or not q.strip():
            raise RuntimeError(f"dev-fresh row {idx} missing/empty question")
    eff_sha, eff_n, _ = _resolve_frozen_dev_fresh_binding(
        path=path,
        rows=rows,
        manifest_path=manifest_path,
        expected_sha256=expected_sha256,
        expected_n=expected_n,
        allow_fixture=allow_fixture,
    )
    if allow_fixture:
        _validate_holdout_integrity(
            label="dev-fresh",
            path=path,
            rows=rows,
            expected_sha256=eff_sha,
            expected_n=eff_n,
            allow_fixture=True,
        )
    return rows


def reconstruct_confirm_holdout(
    confirm_ids_path: Path,
    gsm8k_repo: str,
    gsm8k_config: str,
    gsm8k_rev: str,
    math_repo: str,
    math_rev: str,
    confirm_source_jsonl: Optional[Path] = None,
    allow_small_confirm_fixture: bool = False,
    load_dataset_fn=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Reconstruct confirmation holdout questions from confirm_ids.json and validate hashes.

    Fails closed on missing manifest, revision mismatch, count mismatch, missing IDs,
    invalid rows, or canon_hashes mismatch. Never writes or resamples confirm_ids.json.
    """
    if not confirm_ids_path.is_file():
        raise RuntimeError(f"Missing required confirmation manifest: {confirm_ids_path}")
    try:
        confirm_obj = json.loads(confirm_ids_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed confirmation manifest {confirm_ids_path}: {exc}") from exc
    if not isinstance(confirm_obj, dict):
        raise RuntimeError(f"Confirmation manifest must be a JSON object: {confirm_ids_path}")

    expected_revs = {gsm8k_repo: gsm8k_rev, math_repo: math_rev}
    if confirm_obj.get("dataset_revisions") != expected_revs:
        raise RuntimeError(
            f"confirm_ids dataset_revisions mismatch: "
            f"manifest={confirm_obj.get('dataset_revisions')} expected={expected_revs}"
        )

    manifest_ids = confirm_obj.get("ids")
    if not isinstance(manifest_ids, list) or not manifest_ids or not all(isinstance(x, str) and x for x in manifest_ids):
        raise RuntimeError(f"Invalid ids list in {confirm_ids_path}")
    expected_n = confirm_obj.get("n")
    if isinstance(expected_n, bool) or not isinstance(expected_n, int) or expected_n != len(manifest_ids):
        raise RuntimeError(
            f"confirm_ids count mismatch: len(ids)={len(manifest_ids)} n={expected_n!r}"
        )
    if not (allow_small_confirm_fixture and confirm_source_jsonl is not None):
        if expected_n != REQUIRED_CONFIRM_N:
            raise RuntimeError(
                f"confirm_ids requires n == {REQUIRED_CONFIRM_N}, got {expected_n!r}"
            )
    if len(set(manifest_ids)) != len(manifest_ids):
        raise RuntimeError(f"confirm_ids contains duplicate IDs: {confirm_ids_path}")

    saved_hashes = confirm_obj.get("canon_hashes")
    if not isinstance(saved_hashes, list) or not all(isinstance(x, str) for x in saved_hashes):
        raise RuntimeError(f"Invalid canon_hashes list in {confirm_ids_path}")
    if saved_hashes != sorted(set(saved_hashes)):
        raise RuntimeError(f"canon_hashes in {confirm_ids_path} must be sorted and unique")

    saved_counts = confirm_obj.get("counts")
    if not isinstance(saved_counts, dict):
        raise RuntimeError(f"Invalid counts mapping in {confirm_ids_path}")

    requested = set(manifest_ids)
    recovered: Dict[str, Dict[str, Any]] = {}

    if confirm_source_jsonl is not None:
        if not confirm_source_jsonl.is_file():
            raise RuntimeError(f"Missing --confirm-source-jsonl: {confirm_source_jsonl}")
        for r in read_jsonl(confirm_source_jsonl):
            rid = r.get("id")
            if rid not in requested:
                continue
            if rid in recovered:
                raise RuntimeError("Duplicate recovered confirmation ID")
            q = r.get("question")
            subj = r.get("subject")
            if not isinstance(q, str) or not q.strip() or not isinstance(subj, str) or not subj.strip():
                raise RuntimeError(f"Confirmation source row {rid!r} missing valid question/subject")
            if "[asy]" in q:
                raise RuntimeError(f"Confirmation ID {rid!r} contains [asy]")
            recovered[rid] = {"id": rid, "question": q, "subject": subj}
        recon_mode = "fixture_jsonl"
    else:
        for repo, rev in expected_revs.items():
            if not HEX40_RE.fullmatch(rev):
                raise RuntimeError(f"Confirmation revision for {repo} must be a 40-hex SHA, got {rev!r}")
        if load_dataset_fn is None:
            try:
                from datasets import load_dataset as hf_load_dataset
            except ImportError as exc:
                raise RuntimeError(
                    "datasets package required to reconstruct confirmation holdout from pinned revisions"
                ) from exc
            load_dataset_fn = hf_load_dataset

        ds_gt = load_dataset_fn(gsm8k_repo, gsm8k_config, split="test", revision=gsm8k_rev)
        for i, r in enumerate(ds_gt):
            rid = f"gsm8k-test-{i}"
            if rid not in requested:
                continue
            if rid in recovered:
                raise RuntimeError(f"Duplicate recovered confirmation ID: {rid}")
            ans_raw = r["answer"].split("####")[-1].strip().replace(",", "")
            if not re.fullmatch(r"-?\d+", ans_raw):
                raise RuntimeError(f"Confirmation ID {rid} has non-integer GSM8K answer")
            recovered[rid] = {"id": rid, "question": r["question"], "subject": "gsm8k"}

        for subj in sorted(DEFAULT_MATH_SUBJECTS):
            ds_mt = load_dataset_fn(math_repo, subj, split="test", revision=math_rev)
            for i, r in enumerate(ds_mt):
                rid = f"math-{subj}-test-{i}"
                if rid not in requested:
                    continue
                if rid in recovered:
                    raise RuntimeError(f"Duplicate recovered confirmation ID: {rid}")
                q = r["problem"]
                if "[asy]" in q:
                    raise RuntimeError(f"Confirmation ID {rid} contains [asy]")
                b = _boxed(r["solution"])
                n = _numeric_and_str(b) if b else None
                if n is None:
                    raise RuntimeError(f"Confirmation ID {rid} has non-numeric boxed solution")
                recovered[rid] = {"id": rid, "question": q, "subject": subj}
        recon_mode = "hf_pinned"

    missing_count = sum(1 for rid in manifest_ids if rid not in recovered)
    if missing_count:
        raise RuntimeError(f"Missing {missing_count} confirmation ID(s) during reconstruction")

    ordered = [recovered[rid] for rid in manifest_ids]
    actual_counts = dict(collections.Counter(r["subject"] for r in ordered))
    if actual_counts != saved_counts:
        raise RuntimeError("Confirmation subject counts mismatch against confirm_ids.json")

    actual_hashes = sorted({canon_hash(r["question"]) for r in ordered})
    if actual_hashes != saved_hashes:
        raise RuntimeError("Confirmation canon_hashes mismatch against confirm_ids.json")

    meta = {
        "mode": recon_mode,
        "manifest_sha256": sha256_file(confirm_ids_path),
        "n": len(ordered),
        "counts": actual_counts,
        "dataset_revisions": expected_revs,
        "canon_hashes_count": len(actual_hashes),
        "canon_hashes_digest": sha256_bytes("\n".join(actual_hashes).encode("utf-8")),
    }
    return ordered, meta


# ---------------------------------------------------------------------------
# Holdout decontamination index (keeps protected text out of reports/errors)
# ---------------------------------------------------------------------------
class HoldoutIndex:
    def __init__(self, ngram_size: int = DEFAULT_NGRAM_SIZE) -> None:
        self.ngram_size = ngram_size
        self.splits: Dict[str, Dict[str, Set[str]]] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}

    def add_split(self, name: str, rows: Sequence[Dict[str, Any]]) -> None:
        ids: Set[str] = set()
        hashes: Set[str] = set()
        grams: Set[str] = set()
        short_count = 0
        for r in rows:
            qid = r["id"]
            q = r["question"]
            ids.add(qid)
            hashes.add(canon_hash(q))
            g = word_ngram_hashes(q, self.ngram_size)
            if not g:
                short_count += 1
            else:
                grams.update(g)
        self.splits[name] = {"ids": ids, "hashes": hashes, "grams": grams}
        self.meta[name] = {
            "count": len(rows),
            "unique_ids": len(ids),
            "unique_canon_hashes": len(hashes),
            "short_questions_exact_only": short_count,
            "unique_ngram_hashes": len(grams),
            "canon_hashes_digest": sha256_bytes("\n".join(sorted(hashes)).encode("utf-8")),
        }

    def check(self, qid: str, question_texts: Sequence[str]) -> Optional[str]:
        """Return rejection reason code if candidate overlaps any protected holdout."""
        cand_hashes = {canon_hash(q) for q in question_texts}
        cand_grams: Set[str] = set()
        for q in question_texts:
            cand_grams.update(word_ngram_hashes(q, self.ngram_size))

        for name in sorted(self.splits.keys()):
            s = self.splits[name]
            if qid in s["ids"]:
                return f"rej_holdout_id_{name}"
            if cand_hashes & s["hashes"]:
                return f"rej_holdout_hash_{name}"
            if cand_grams and (cand_grams & s["grams"]):
                return f"rej_holdout_ngram{self.ngram_size}_{name}"
        return None


# ---------------------------------------------------------------------------
# Stratification & nested subset generation
# ---------------------------------------------------------------------------
def _largest_remainder_alloc(stratum_sizes: Dict[str, int], target_n: int) -> Dict[str, int]:
    total = sum(stratum_sizes.values())
    if target_n > total:
        raise ValueError(f"target_n={target_n} exceeds total={total}")
    if target_n == total:
        return dict(stratum_sizes)
    quotas: Dict[str, float] = {k: (v * target_n) / total for k, v in stratum_sizes.items()}
    alloc = {k: int(math.floor(quotas[k])) for k in stratum_sizes}
    remainder = target_n - sum(alloc.values())
    order = sorted(
        stratum_sizes.keys(),
        key=lambda k: (-(quotas[k] - alloc[k]), k),
    )
    for k in order:
        if remainder <= 0:
            break
        if alloc[k] < stratum_sizes[k]:
            alloc[k] += 1
            remainder -= 1
    return alloc


def build_nested_stratified_subsets(
    items: Sequence[Dict[str, Any]],
    subset_sizes: Sequence[int],
    seed: int,
) -> Tuple[Dict[int, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Produce deterministic, stratified, strictly nested subsets.

    Each stratum (`gsm8k`, and each MATH `subject`) is sorted deterministically
    by `(id, canon_hash)`, shuffled with a single seeded RNG, and sliced by
    prefix for each target N. Because largest-remainder allocations can differ
    by 1 on rounding ties, we clamp each stratum's allocation to be >= the
    previous smaller subset's allocation (strict nesting invariant).
    """
    by_stratum: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for it in items:
        by_stratum[it["subject"]].append(it)

    rng = random.Random(seed)
    shuffled: Dict[str, List[Dict[str, Any]]] = {}
    for subj in sorted(by_stratum.keys()):
        rows = sorted(by_stratum[subj], key=lambda r: (r["id"], r["canon_hash"]))
        rng.shuffle(rows)
        shuffled[subj] = rows

    stratum_caps = {subj: len(rows) for subj, rows in shuffled.items()}
    total_avail = sum(stratum_caps.values())

    subsets: Dict[int, List[Dict[str, Any]]] = {}
    stats: List[Dict[str, Any]] = []
    prev_alloc: Dict[str, int] = {subj: 0 for subj in sorted(shuffled.keys())}

    for n in sorted({int(x) for x in subset_sizes if int(x) > 0}):
        if n > total_avail:
            stats.append({
                "target_n": n,
                "created": False,
                "shortfall": True,
                "actual_unique_available": total_avail,
                "shortfall_count": n - total_avail,
            })
            continue
        alloc = _largest_remainder_alloc(stratum_caps, n)
        # Enforce monotonicity per stratum for strict subset nesting.
        deficit = 0
        for subj in sorted(alloc.keys()):
            if alloc[subj] < prev_alloc[subj]:
                deficit += prev_alloc[subj] - alloc[subj]
                alloc[subj] = prev_alloc[subj]
        if deficit > 0:
            # Reduce from strata with slack above prev_alloc, largest slack first.
            for subj in sorted(alloc.keys(), key=lambda s: (-(alloc[s] - prev_alloc[s]), s)):
                if deficit <= 0:
                    break
                take = min(deficit, alloc[subj] - prev_alloc[subj])
                alloc[subj] -= take
                deficit -= take
        assert sum(alloc.values()) == n, f"Allocation sum mismatch: {sum(alloc.values())} != {n}"
        assert all(alloc[s] >= prev_alloc[s] for s in alloc), "Nesting invariant violated"

        selected: List[Dict[str, Any]] = []
        for subj in sorted(shuffled.keys()):
            selected.extend(shuffled[subj][:alloc[subj]])
        selected.sort(key=lambda r: r["id"])
        subsets[n] = selected
        prev_alloc = dict(alloc)
        stats.append({
            "target_n": n,
            "created": True,
            "shortfall": False,
            "actual_n": len(selected),
            "counts_by_subject": {k: v for k, v in sorted(alloc.items())},
            "strictly_contains_prev": True,
        })

    return subsets, stats


def select_audit_sample(
    items: Sequence[Dict[str, Any]],
    audit_n: int,
    seed: int,
) -> List[Dict[str, Any]]:
    if not items or audit_n <= 0:
        return []
    n = min(audit_n, len(items))
    subsets, _ = build_nested_stratified_subsets(items, [n], seed=seed + 7919)
    return subsets[n]


# ---------------------------------------------------------------------------
# swarmh grade cross-check
# ---------------------------------------------------------------------------
def find_swarmh_binary(explicit: Optional[Path] = None) -> Optional[Path]:
    if explicit is not None:
        return explicit if explicit.is_file() and os.access(explicit, os.X_OK) else None
    for cand in (
        _REPO_ROOT / "harness" / "target-dev" / "debug" / "swarmh",
        _REPO_ROOT / "harness" / "target" / "release" / "swarmh",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def crosscheck_with_swarmh(
    records: Sequence[Dict[str, Any]],
    swarmh_bin: Path,
    rel_tol: float,
) -> Dict[str, Any]:
    if not records:
        return {
            "checked": True,
            "passed": True,
            "count": 0,
            "mismatches": 0,
            "binary": str(swarmh_bin),
        }
    with tempfile.TemporaryDirectory(prefix="openmath_swarmh_") as td:
        in_path = Path(td) / "answers.jsonl"
        out_path = Path(td) / "graded.jsonl"
        in_rows = [
            {
                "id": r["id"],
                "want": r["want"],
                "kind": r["kind"],
                "raw": r["solution"],
            }
            for r in records
        ]
        atomic_write_jsonl(in_path, in_rows)
        proc = subprocess.run(
            [str(swarmh_bin), "grade", str(in_path), "--rel-tol", str(rel_tol), "--out", str(out_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"swarmh grade failed (exit={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        graded_rows = read_jsonl(out_path)
        if len(graded_rows) != len(records):
            raise RuntimeError(
                f"swarmh grade output count mismatch: got={len(graded_rows)} expected={len(records)}"
            )
        mismatches = 0
        for rec, gr in zip(records, graded_rows):
            py_gr = grade_record(
                {"id": rec["id"], "want": rec["want"], "kind": rec["kind"], "raw": rec["solution"]},
                rel_tol=rel_tol,
            )
            if not gr.get("pass") or gr.get("pass") != py_gr["pass"] or gr.get("reason") != py_gr["reason"]:
                mismatches += 1
        if mismatches:
            raise RuntimeError(f"swarmh grade cross-check failed: {mismatches} mismatch(es) out of {len(records)}")
        return {
            "checked": True,
            "passed": True,
            "count": len(records),
            "mismatches": 0,
            "binary": str(swarmh_bin),
        }


# ---------------------------------------------------------------------------
# OpenMathInstruct-2 input streaming
# ---------------------------------------------------------------------------
def iter_openmath_rows(
    input_jsonl: Optional[Path],
    openmath_repo: str,
    openmath_rev: Optional[str],
    openmath_split: str,
    max_stream_rows: Optional[int],
    load_dataset_fn=None,
) -> Tuple[Iterable[Dict[str, Any]], Dict[str, Any]]:
    if input_jsonl is not None:
        if not input_jsonl.is_file():
            raise RuntimeError(f"Missing --input-jsonl file: {input_jsonl}")
        def _gen_fixture():
            count = 0
            with input_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    yield json.loads(line)
                    count += 1
                    if max_stream_rows is not None and count >= max_stream_rows:
                        break
        meta = {
            "mode": "fixture_jsonl",
            "repo": openmath_repo,
            "revision": openmath_rev or "fixture",
            "split": openmath_split,
            "input_jsonl_sha256": sha256_file(input_jsonl),
            "max_stream_rows": max_stream_rows,
        }
        return _gen_fixture(), meta

    if not openmath_rev or not HEX40_RE.fullmatch(openmath_rev):
        raise RuntimeError(
            "Live streaming requires --openmath-revision pinned to a 40-char lowercase hex commit SHA."
        )
    if load_dataset_fn is None:
        try:
            from datasets import load_dataset as hf_load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "datasets package required for live streaming from Hugging Face."
            ) from exc
        load_dataset_fn = hf_load_dataset

    ds = load_dataset_fn(openmath_repo, split=openmath_split, revision=openmath_rev, streaming=True)
    def _gen_stream():
        count = 0
        for row in ds:
            yield dict(row)
            count += 1
            if max_stream_rows is not None and count >= max_stream_rows:
                break
    meta = {
        "mode": "hf_streaming",
        "repo": openmath_repo,
        "revision": openmath_rev,
        "split": openmath_split,
        "max_stream_rows": max_stream_rows,
    }
    return _gen_stream(), meta


# ---------------------------------------------------------------------------
# Existing pool compatibility loader
# ---------------------------------------------------------------------------
def load_existing_pool(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        raise RuntimeError(f"Missing existing pool file: {path}")
    rows = read_jsonl(path)
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        rid = r.get("id")
        q = r.get("question")
        if not isinstance(rid, str) or not isinstance(q, str):
            raise RuntimeError(f"Invalid row in existing pool {path}")
        out[rid] = r
    return out


def load_existing_self_keys(path: Optional[Path]) -> Set[Tuple[str, str]]:
    if path is None:
        return set()
    if not path.is_file():
        raise RuntimeError(f"Missing --existing-self-items file: {path}")
    keys: Set[Tuple[str, str]] = set()
    for r in read_jsonl(path):
        rid = r.get("id")
        reply = r.get("reply") if isinstance(r.get("reply"), str) else r.get("raw")
        if isinstance(rid, str) and isinstance(reply, str):
            keys.add((rid, reply.strip()))
    return keys


def verify_audit_signoff(
    signoff_path: Optional[Path],
    audit_path: Path,
    audit_rows: Sequence[Dict[str, Any]],
    required_audit_n: int = DEFAULT_AUDIT_N,
) -> Dict[str, Any]:
    """Validate an explicit sign-off record for the completed 30-example audit."""
    audit_sha = sha256_file(audit_path)
    actual_n = len(audit_rows)
    base: Dict[str, Any] = {
        "required_n": required_audit_n,
        "actual_n": actual_n,
        "audit_file": audit_path.name,
        "audit_sha256": audit_sha,
        "signoff_provided": signoff_path is not None,
        "completed": False,
    }
    if signoff_path is None:
        return base
    if not signoff_path.is_file():
        raise RuntimeError(f"Missing --audit-signoff file: {signoff_path}")
    try:
        obj = json.loads(signoff_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Malformed --audit-signoff JSON {signoff_path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise RuntimeError(f"--audit-signoff must be a JSON object: {signoff_path}")
    if actual_n != required_audit_n:
        raise RuntimeError(
            f"Audit sign-off requires exactly {required_audit_n} audited examples, got {actual_n}"
        )
    if obj.get("status") != "approved":
        raise RuntimeError(f"Audit sign-off status must be 'approved', got {obj.get('status')!r}")
    reviewer = obj.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise RuntimeError("Audit sign-off must include a non-empty 'reviewer' string")
    reviewed_count = obj.get("reviewed_count")
    if isinstance(reviewed_count, bool) or reviewed_count != required_audit_n:
        raise RuntimeError(
            f"Audit sign-off reviewed_count must equal {required_audit_n}, got {reviewed_count!r}"
        )
    signed_sha = obj.get("audit_sha256")
    if not isinstance(signed_sha, str) or signed_sha != audit_sha:
        raise RuntimeError(
            f"Audit sign-off audit_sha256 mismatch: signoff={signed_sha!r} actual={audit_sha}"
        )
    reviewed_ids = obj.get("reviewed_ids")
    expected_ids = [r["id"] for r in audit_rows]
    if reviewed_ids is not None:
        if (
            not isinstance(reviewed_ids, list)
            or len(reviewed_ids) != required_audit_n
            or not all(isinstance(x, str) and x for x in reviewed_ids)
            or len(set(reviewed_ids)) != required_audit_n
            or set(reviewed_ids) != set(expected_ids)
        ):
            raise RuntimeError("Audit sign-off reviewed_ids do not match the audit sample exactly")
    base.update({
        "completed": True,
        "status": "approved",
        "reviewer": reviewer.strip(),
        "reviewed_count": reviewed_count,
        "signoff_sha256": sha256_file(signoff_path),
    })
    return base


def _candidate_rank_key(cand: Dict[str, Any]) -> Tuple[int, int, str, str]:
    return (cand["total_tokens"], len(cand["solution"]), cand["solution_sha256"], cand["id"])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(
    *,
    out_dir: Path,
    input_jsonl: Optional[Path] = None,
    openmath_repo: str = DEFAULT_OPENMATH_REPO,
    openmath_revision: Optional[str] = None,
    openmath_split: str = DEFAULT_OPENMATH_SPLIT,
    max_stream_rows: Optional[int] = None,
    ref_jsonl: Optional[Path] = None,
    gsm8k_repo: str = DEFAULT_GSM8K_REPO,
    gsm8k_config: str = DEFAULT_GSM8K_CONFIG,
    gsm8k_revision: str = DEFAULT_GSM8K_REV,
    math_repo: str = DEFAULT_MATH_REPO,
    math_revision: str = DEFAULT_MATH_REV,
    dev200_path: Path = _REPO_ROOT / "eval" / "dev200.jsonl",
    dev200_expected_sha256: Optional[str] = None,
    dev200_expected_n: Optional[int] = None,
    confirm_ids_path: Path = _REPO_ROOT / "colab" / "ckpt" / "pool" / "confirm_ids.json",
    confirm_source_jsonl: Optional[Path] = None,
    allow_small_confirm_fixture: bool = False,
    dev_fresh_path: Optional[Path] = None,
    dev_fresh_manifest_path: Optional[Path] = None,
    dev_fresh_expected_sha256: Optional[str] = None,
    dev_fresh_expected_n: Optional[int] = None,
    allow_small_dev_fixture: bool = False,
    existing_pool_path: Path = _REPO_ROOT / "colab" / "ckpt" / "pool" / "pool.jsonl",
    existing_self_items_path: Optional[Path] = None,
    fixtures_path: Path = _REPO_ROOT / "colab" / "grader_fixtures.jsonl",
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str = DEFAULT_MODEL_REV,
    tokenizer: Any = None,
    allow_mock_tokenizer: bool = False,
    thinking: bool = False,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    min_reasoning_chars: int = DEFAULT_MIN_REASONING_CHARS,
    min_reasoning_words: int = DEFAULT_MIN_REASONING_WORDS,
    rel_tol: float = DEFAULT_REL_TOL,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    subset_sizes: Sequence[int] = DEFAULT_SUBSET_SIZES,
    audit_n: int = DEFAULT_AUDIT_N,
    audit_signoff_path: Optional[Path] = None,
    seed: int = DEFAULT_SEED,
    swarmh_bin: Optional[Path] = None,
    skip_swarmh_check: bool = False,
    overwrite: bool = False,
    load_dataset_fn=None,
) -> Dict[str, Any]:
    check_safe_out_dir(out_dir, overwrite=overwrite)
    if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise RuntimeError(f"max_seq_len must be a positive integer, got {max_seq_len!r}")
    if isinstance(ngram_size, bool) or not isinstance(ngram_size, int) or ngram_size <= 0:
        raise RuntimeError(f"ngram_size must be a positive integer, got {ngram_size!r}")

    # 1. Verify project grader parity against golden fixtures before doing any work.
    if not fixtures_path.is_file():
        raise RuntimeError(f"Missing grader fixtures file: {fixtures_path}")
    fixtures_count = verify_grader_fixtures(fixtures_path)

    # 2. Load & validate all THREE protected holdouts first (fail closed).
    eff_dev200_sha = (
        dev200_expected_sha256
        if (allow_small_dev_fixture or dev200_expected_sha256 is not None)
        else FROZEN_DEV200_SHA256
    )
    eff_dev200_n = (
        dev200_expected_n
        if (allow_small_dev_fixture or dev200_expected_n is not None)
        else REQUIRED_DEV200_N
    )
    dev200_rows = load_dev200_holdout(
        dev200_path,
        expected_sha256=eff_dev200_sha,
        expected_n=eff_dev200_n,
        allow_fixture=allow_small_dev_fixture,
    )
    dev_fresh_rows = load_dev_fresh_holdout(
        dev_fresh_path,
        manifest_path=dev_fresh_manifest_path,
        expected_sha256=dev_fresh_expected_sha256,
        expected_n=dev_fresh_expected_n,
        allow_fixture=allow_small_dev_fixture,
    )
    dev200_sha = sha256_file(dev200_path)
    dev_fresh_sha = sha256_file(dev_fresh_path) if dev_fresh_path else None
    dev_fresh_manifest_sha = sha256_file(dev_fresh_manifest_path) if dev_fresh_manifest_path else None
    dev200_verified_frozen = (
        not allow_small_dev_fixture
        and eff_dev200_sha == FROZEN_DEV200_SHA256
        and eff_dev200_n == REQUIRED_DEV200_N
        and dev200_sha == FROZEN_DEV200_SHA256
        and len(dev200_rows) == REQUIRED_DEV200_N
    )
    dev_fresh_verified_frozen = False
    if not allow_small_dev_fixture and dev_fresh_path is not None:
        frozen_sha, frozen_n, _ = _resolve_frozen_dev_fresh_binding(
            path=dev_fresh_path,
            rows=dev_fresh_rows,
            manifest_path=dev_fresh_manifest_path,
            expected_sha256=dev_fresh_expected_sha256,
            expected_n=dev_fresh_expected_n,
            allow_fixture=False,
        )
        dev_fresh_verified_frozen = (
            frozen_sha is not None
            and frozen_n is not None
            and dev_fresh_sha == frozen_sha
            and len(dev_fresh_rows) == frozen_n
        )
    confirm_rows, confirm_meta = reconstruct_confirm_holdout(
        confirm_ids_path=confirm_ids_path,
        gsm8k_repo=gsm8k_repo,
        gsm8k_config=gsm8k_config,
        gsm8k_rev=gsm8k_revision,
        math_repo=math_repo,
        math_rev=math_revision,
        confirm_source_jsonl=confirm_source_jsonl,
        allow_small_confirm_fixture=allow_small_confirm_fixture,
        load_dataset_fn=load_dataset_fn,
    )

    holdouts = HoldoutIndex(ngram_size=ngram_size)
    holdouts.add_split("dev200", dev200_rows)
    holdouts.add_split("confirm", confirm_rows)
    holdouts.add_split("dev_fresh", dev_fresh_rows)

    # 3. Load tokenizer (real pinned HF tokenizer unless offline mock explicitly requested).
    if tokenizer is not None:
        tok = tokenizer
        tokenizer_kind = "injected"
        production_ready = False
    elif allow_mock_tokenizer:
        tok = _MockTokenizer()
        tokenizer_kind = "mock"
        production_ready = False
    else:
        tok = load_real_tokenizer(model_id, model_revision)
        tokenizer_kind = "hf_pinned"
        production_ready = True

    _, enable_thinking_honoured = format_prompt_text(tok, "2 + 2?" + BARE_SUFFIX, thinking)

    # 4. Load pinned official training references & existing pool.
    ref_index, ambiguous_refs, ref_meta = load_reference_index(
        ref_jsonl=ref_jsonl,
        gsm8k_repo=gsm8k_repo,
        gsm8k_config=gsm8k_config,
        gsm8k_rev=gsm8k_revision,
        math_repo=math_repo,
        math_rev=math_revision,
        load_dataset_fn=load_dataset_fn,
    )
    existing_pool = load_existing_pool(existing_pool_path)
    existing_self_keys = load_existing_self_keys(existing_self_items_path)

    # 5. Stream OpenMathInstruct-2 (or read offline fixture).
    row_iter, openmath_meta = iter_openmath_rows(
        input_jsonl=input_jsonl,
        openmath_repo=openmath_repo,
        openmath_rev=openmath_revision,
        openmath_split=openmath_split,
        max_stream_rows=max_stream_rows,
        load_dataset_fn=load_dataset_fn,
    )

    rejections: collections.Counter = collections.Counter()
    observed_sources: collections.Counter = collections.Counter()
    expected_answer_diag: collections.Counter = collections.Counter()
    input_rows = 0

    # Per (qid, canonical solution hash): keep the deterministic minimum candidate
    # BEFORE selecting the shortest solution per question (order-independent).
    best_by_sol_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    dedup_duplicate_solution = 0

    for row in row_iter:
        input_rows += 1
        if not isinstance(row, dict):
            rejections["rej_empty_or_malformed_row"] += 1
            continue

        raw_source = row.get("problem_source")
        src_key = raw_source.strip().lower() if isinstance(raw_source, str) else ""
        observed_sources[src_key or "<missing>"] += 1

        if src_key in AUGMENTED_SOURCES:
            rejections["rej_source_augmented"] += 1
            continue
        if src_key not in ALLOWED_ORIGINAL_SOURCES:
            rejections["rej_source_unknown_or_missing"] += 1
            continue

        problem = row.get("problem")
        raw_sol = row.get("generated_solution")
        if not isinstance(problem, str) or not problem.strip() or not isinstance(raw_sol, str) or not raw_sol.strip():
            rejections["rej_empty_or_malformed_row"] += 1
            continue

        ph = canon_hash(problem)
        join_key = (src_key, ph)
        if join_key in ambiguous_refs:
            rejections["rej_ambiguous_ref"] += 1
            continue
        ref = ref_index.get(join_key)
        if ref is None:
            # Check if question exists under the other source to report mismatch cleanly.
            other_src = "math" if src_key == "gsm8k" else "gsm8k"
            if (other_src, ph) in ref_index:
                rejections["rej_source_mismatch"] += 1
            else:
                rejections["rej_no_ref_match"] += 1
            continue

        # Decontaminate against dev200, confirmation, and frozen dev-fresh.
        # Checks ID, canonical hash (both OpenMath and ref texts), and 13-word n-grams.
        holdout_rej = holdouts.check(ref["id"], (problem, ref["question"]))
        if holdout_rej is not None:
            rejections[holdout_rej] += 1
            continue

        # Independently extract, normalize, and format solution (never replaces with gold).
        formatted_sol, norm_ans, sol_rej = extract_and_format_solution(
            raw_sol,
            min_reasoning_chars=min_reasoning_chars,
            min_reasoning_words=min_reasoning_words,
        )
        if sol_rej is not None or formatted_sol is None or norm_ans is None:
            rejections[sol_rej or "rej_solution_format"] += 1
            continue

        # Diagnostic comparison against OpenMath's own expected_answer (never used as label!).
        exp_ans = row.get("expected_answer")
        if isinstance(exp_ans, str) and exp_ans.strip():
            _, exp_rat, exp_err = normalize_numeric_answer(exp_ans)
            if exp_err is None and exp_rat is not None:
                got_rat = parse_rational(norm_ans)
                expected_answer_diag["match" if exp_rat == got_rat else "mismatch"] += 1
            else:
                expected_answer_diag["unparseable"] += 1

        # Verify against pinned official training reference using exact project grader.
        graded = grade_record(
            {"id": ref["id"], "want": ref["want"], "kind": ref["kind"], "raw": formatted_sol},
            rel_tol=rel_tol,
        )
        if not graded["pass"]:
            rejections["rej_grader_fail"] += 1
            continue

        # Exact chat formatting, tokenization, hard 2,048 cap (no truncation), EOS supervision.
        ex, p_tok, c_tok, total_tok = build_training_example(
            ref["question"], formatted_sol, tok, thinking=thinking, max_seq_len=max_seq_len
        )
        if ex is None:
            rejections["rej_over_len"] += 1
            continue
        try:
            assert_eos_supervision(ex, tok, label=f"openmath/{ref['id']}")
        except RuntimeError:
            rejections["rej_eos_supervision"] += 1
            continue

        # Solution deduplication: keep deterministic minimum per (qid, canonical solution hash).
        sol_canon_h = canon_hash(formatted_sol)
        dedup_key = (ref["id"], sol_canon_h)
        sol_sha = sha256_bytes(formatted_sol.encode("utf-8"))
        reasoning_chars = len(_strip_think_blocks(formatted_sol.rsplit("\n\nANSWER:", 1)[0]).strip())
        cand = {
            "id": ref["id"],
            "question": ref["question"],
            "solution": formatted_sol,
            "canon_hash": ref["canon_hash"],
            "subject": ref["subject"],
            "level": ref["level"],
            "source": ref["source"],
            "problem_source": src_key,
            "kind": ref["kind"],
            "want": ref["want"],
            "ref_repo": ref["ref_repo"],
            "ref_revision": ref["ref_revision"],
            "ref_split": ref["ref_split"],
            "openmath_repo": openmath_meta["repo"],
            "openmath_revision": openmath_meta["revision"],
            "openmath_split": openmath_meta["split"],
            "solution_sha256": sol_sha,
            "extracted_answer_normalized": norm_ans,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": total_tok,
            "reasoning_chars": reasoning_chars,
        }
        prev_cand = best_by_sol_key.get(dedup_key)
        if prev_cand is None:
            best_by_sol_key[dedup_key] = cand
        else:
            dedup_duplicate_solution += 1
            if _candidate_rank_key(cand) < _candidate_rank_key(prev_cand):
                best_by_sol_key[dedup_key] = cand

    # 6. Deduplicate questions: keep the deterministic minimum candidate per canonical question.
    candidates_by_canon_hash: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for cand in best_by_sol_key.values():
        candidates_by_canon_hash[cand["canon_hash"]].append(cand)

    unique_items: List[Dict[str, Any]] = []
    dedup_nonbest_solution = 0
    for ch in sorted(candidates_by_canon_hash.keys()):
        cands = candidates_by_canon_hash[ch]
        cands.sort(key=_candidate_rank_key)
        unique_items.append(cands[0])
        dedup_nonbest_solution += len(cands) - 1
    unique_items.sort(key=lambda r: r["id"])

    # Reconciliation invariant: every single input row accounted for exactly once.
    rej_total = sum(rejections.values())
    reconciled_total = rej_total + dedup_duplicate_solution + dedup_nonbest_solution + len(unique_items)
    if reconciled_total != input_rows:
        raise RuntimeError(
            f"Reconciliation invariant FAILED: input_rows={input_rows} != "
            f"rejections({rej_total}) + dup_sol({dedup_duplicate_solution}) + "
            f"nonbest_sol({dedup_nonbest_solution}) + unique_kept({len(unique_items)}) = {reconciled_total}"
        )

    # Defense-in-depth post-selection holdout check.
    for it in unique_items:
        post_rej = holdouts.check(it["id"], (it["question"],))
        if post_rej is not None:
            raise RuntimeError(f"POST-SELECTION LEAK DETECTED: {post_rej}")

    # 7. Cross-check exported unique rows with `swarmh grade`.
    if skip_swarmh_check:
        swarmh_meta = {"checked": False, "passed": None, "reason": "skipped_by_flag"}
    else:
        resolved_swarmh = find_swarmh_binary(swarmh_bin)
        if resolved_swarmh is None:
            raise RuntimeError(
                "swarmh binary not found for cross-check (pass --swarmh-bin or --skip-swarmh-check)."
            )
        swarmh_meta = crosscheck_with_swarmh(unique_items, resolved_swarmh, rel_tol=rel_tol)

    # 8. Build seeded, stratified nested subsets & existing-pool compatible subset.
    subsets, subset_stats = build_nested_stratified_subsets(unique_items, subset_sizes, seed=seed)
    membership_by_id: Dict[str, List[int]] = collections.defaultdict(list)
    for n, rows in sorted(subsets.items()):
        for r in rows:
            membership_by_id[r["id"]].append(n)

    existing_pool_subset = [
        it for it in unique_items
        if it["id"] in existing_pool
        and canon_hash(it["question"]) == canon_hash(existing_pool[it["id"]]["question"])
        and (it["id"], it["solution"]) not in existing_self_keys
    ]
    existing_pool_collisions = sum(
        1 for it in unique_items
        if it["id"] in existing_pool
        and canon_hash(it["question"]) == canon_hash(existing_pool[it["id"]]["question"])
        and (it["id"], it["solution"]) in existing_self_keys
    )

    audit_items = select_audit_sample(unique_items, audit_n=audit_n, seed=seed)

    # 9. Write all outputs atomically.
    out_dir.mkdir(parents=True, exist_ok=True)
    output_files: Dict[str, Dict[str, Any]] = {}

    def _export_train_jsonl(name: str, rows: Sequence[Dict[str, Any]]) -> None:
        payload = [
            {"id": r["id"], "question": r["question"], "solution": r["solution"]}
            for r in rows
        ]
        sha = atomic_write_jsonl(out_dir / name, payload)
        output_files[name] = {"rows": len(payload), "sha256": sha}

    _export_train_jsonl("expanded_unique.jsonl", unique_items)
    _export_train_jsonl("existing_pool_subset.jsonl", existing_pool_subset)
    for n, rows in sorted(subsets.items()):
        _export_train_jsonl(f"subset_{n}.jsonl", rows)

    # Authoritative expanded-pool manifest (references + provenance; no holdout text).
    expanded_entries = [
        {
            "id": r["id"],
            "canon_hash": r["canon_hash"],
            "source": r["source"],
            "problem_source": r["problem_source"],
            "subject": r["subject"],
            "level": r["level"],
            "kind": r["kind"],
            "want": r["want"],
            "ref_repo": r["ref_repo"],
            "ref_revision": r["ref_revision"],
            "ref_split": r["ref_split"],
            "openmath_repo": r["openmath_repo"],
            "openmath_revision": r["openmath_revision"],
            "openmath_split": r["openmath_split"],
            "solution_sha256": r["solution_sha256"],
            "extracted_answer_normalized": r["extracted_answer_normalized"],
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "total_tokens": r["total_tokens"],
            "reasoning_chars": r["reasoning_chars"],
            "subset_memberships": membership_by_id.get(r["id"], []),
            "in_existing_pool": (
                r["id"] in existing_pool
                and canon_hash(r["question"]) == canon_hash(existing_pool[r["id"]]["question"])
            ),
        }
        for r in unique_items
    ]
    exp_manifest_obj = {
        "schema_version": SCHEMA_VERSION,
        "count": len(expanded_entries),
        "rows": expanded_entries,
    }
    atomic_write_json(out_dir / "expanded_pool_manifest.json", exp_manifest_obj)
    output_files["expanded_pool_manifest.json"] = {
        "rows": len(expanded_entries),
        "sha256": sha256_file(out_dir / "expanded_pool_manifest.json"),
    }

    # Audit sample (30 stratified accepted examples, no holdout text).
    audit_payload = [
        {
            "id": r["id"],
            "subject": r["subject"],
            "level": r["level"],
            "kind": r["kind"],
            "want": r["want"],
            "extracted_answer_normalized": r["extracted_answer_normalized"],
            "total_tokens": r["total_tokens"],
            "reasoning_chars": r["reasoning_chars"],
            "question": r["question"],
            "solution": r["solution"],
        }
        for r in audit_items
    ]
    audit_path = out_dir / f"audit_{audit_n}.jsonl"
    audit_sha = atomic_write_jsonl(audit_path, audit_payload)
    output_files[f"audit_{audit_n}.jsonl"] = {"rows": len(audit_payload), "sha256": audit_sha}
    audit_status = verify_audit_signoff(
        signoff_path=audit_signoff_path,
        audit_path=audit_path,
        audit_rows=audit_payload,
        required_audit_n=DEFAULT_AUDIT_N,
    )

    counts_by_subject = dict(sorted(collections.Counter(r["subject"] for r in unique_items).items()))
    counts_by_source = dict(sorted(collections.Counter(r["source"] for r in unique_items).items()))
    counts_by_level = dict(
        sorted(collections.Counter(str(r["level"]) for r in unique_items if r["level"] is not None).items())
    )
    token_lens = [r["total_tokens"] for r in unique_items]
    token_stats = (
        {
            "min": min(token_lens),
            "median": sorted(token_lens)[len(token_lens) // 2],
            "p95": sorted(token_lens)[min(len(token_lens) - 1, int(0.95 * len(token_lens)))],
            "max": max(token_lens),
            "mean": round(sum(token_lens) / len(token_lens), 2),
        }
        if token_lens
        else {}
    )

    deterministic_digest = sha256_bytes(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "seed": seed,
                "output_files": output_files,
                "rejections": dict(sorted(rejections.items())),
                "unique_questions_kept": len(unique_items),
            },
            sort_keys=True,
        ).encode("utf-8")
    )

    actual_max_tokens = max((r["total_tokens"] for r in unique_items), default=0)
    token_ceiling_ok = (
        isinstance(max_seq_len, int)
        and not isinstance(max_seq_len, bool)
        and 0 < max_seq_len <= DEFAULT_MAX_SEQ_LEN
        and actual_max_tokens <= DEFAULT_MAX_SEQ_LEN
    )
    ngram_protection_ok = (
        isinstance(ngram_size, int)
        and not isinstance(ngram_size, bool)
        and 1 <= ngram_size <= DEFAULT_NGRAM_SIZE
        and holdouts.ngram_size <= DEFAULT_NGRAM_SIZE
    )
    rel_tol_ok = math.isfinite(rel_tol) and 0.0 <= rel_tol <= DEFAULT_REL_TOL
    production_gates: Dict[str, bool] = {
        "hf_pinned_tokenizer": production_ready,
        "hf_streaming_openmath": openmath_meta["mode"] == "hf_streaming",
        "hf_pinned_references": ref_meta["mode"] == "hf_pinned",
        "hf_pinned_confirm": (
            confirm_meta["mode"] == "hf_pinned"
            and confirm_meta.get("n") == REQUIRED_CONFIRM_N
        ),
        "dev200_frozen_verified": dev200_verified_frozen,
        "dev_fresh_frozen_verified": dev_fresh_verified_frozen,
        "swarmh_crosscheck_passed": swarmh_meta.get("passed") is True,
        "token_ceiling_2048_enforced": token_ceiling_ok,
        "ngram_13_protection_enforced": ngram_protection_ok,
        "rel_tol_enforced": rel_tol_ok,
        "reasoning_audit_completed": (
            audit_n == DEFAULT_AUDIT_N
            and audit_status["completed"] is True
        ),
    }

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "production_ready": all(production_gates.values()),
        "production_gates": production_gates,
        "audit_status": audit_status,
        "deterministic_digest": deterministic_digest,
        "seed": seed,
        "config": {
            "max_seq_len": max_seq_len,
            "thinking": thinking,
            "min_reasoning_chars": min_reasoning_chars,
            "min_reasoning_words": min_reasoning_words,
            "rel_tol": rel_tol,
            "ngram_size": ngram_size,
            "subset_sizes": list(subset_sizes),
            "audit_n": audit_n,
        },
        "tokenizer": {
            "kind": tokenizer_kind,
            "model_id": model_id,
            "model_revision": model_revision,
            "name_or_path": getattr(tok, "name_or_path", None),
            "eos_token_id": getattr(tok, "eos_token_id", None),
            "enable_thinking_honoured": enable_thinking_honoured,
        },
        "openmath_source": openmath_meta,
        "references": ref_meta,
        "confirm_reconstruction": confirm_meta,
        "holdouts": {
            "dev200_sha256": dev200_sha,
            "dev200_expected_sha256": eff_dev200_sha,
            "dev200_expected_n": eff_dev200_n,
            "dev200_verified_frozen": dev200_verified_frozen,
            "dev_fresh_sha256": dev_fresh_sha,
            "dev_fresh_manifest_sha256": dev_fresh_manifest_sha,
            "dev_fresh_frozen_sha256": FROZEN_DEV_FRESH_SHA256,
            "dev_fresh_frozen_n": FROZEN_DEV_FRESH_N,
            "dev_fresh_frozen_manifest_sha256": FROZEN_DEV_FRESH_MANIFEST_SHA256,
            "dev_fresh_expected_sha256": dev_fresh_expected_sha256,
            "dev_fresh_expected_n": dev_fresh_expected_n,
            "dev_fresh_verified_frozen": dev_fresh_verified_frozen,
            "confirm_ids_sha256": sha256_file(confirm_ids_path),
            "splits": holdouts.meta,
        },
        "grader_fixtures_verified": fixtures_count,
        "swarmh_crosscheck": swarmh_meta,
        "observed_problem_sources": dict(sorted(observed_sources.items())),
        "expected_answer_diagnostic": dict(sorted(expected_answer_diag.items())),
        "reconciliation": {
            "input_rows": input_rows,
            "rejections_total": rej_total,
            "dedup_duplicate_solution": dedup_duplicate_solution,
            "dedup_nonbest_solution": dedup_nonbest_solution,
            "unique_questions_kept": len(unique_items),
            "reconciled_total": reconciled_total,
            "reconciled": True,
        },
        "rejections": dict(sorted(rejections.items())),
        "yield": {
            "unique_questions_kept": len(unique_items),
            "counts_by_source": counts_by_source,
            "counts_by_subject": counts_by_subject,
            "counts_by_level": counts_by_level,
            "total_token_stats": token_stats,
            "existing_pool_total": len(existing_pool),
            "existing_pool_compatible_count": len(existing_pool_subset),
            "existing_pool_self_collisions_excluded": existing_pool_collisions,
        },
        "subsets": subset_stats,
        "output_files": output_files,
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare decontaminated OpenMathInstruct-2 training subsets for E3.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory (must not be inside colab/ckpt or eval).")
    p.add_argument("--input-jsonl", type=Path, default=None, help="Offline OpenMathInstruct-2 JSONL fixture.")
    p.add_argument("--openmath-repo", default=DEFAULT_OPENMATH_REPO)
    p.add_argument("--openmath-revision", default=None, help="Pinned 40-hex commit SHA (required for live streaming).")
    p.add_argument("--openmath-split", default=DEFAULT_OPENMATH_SPLIT)
    p.add_argument("--max-stream-rows", type=int, default=None)
    p.add_argument("--ref-jsonl", type=Path, default=None, help="Offline official training reference JSONL.")
    p.add_argument("--gsm8k-repo", default=DEFAULT_GSM8K_REPO)
    p.add_argument("--gsm8k-config", default=DEFAULT_GSM8K_CONFIG)
    p.add_argument("--gsm8k-revision", default=DEFAULT_GSM8K_REV)
    p.add_argument("--math-repo", default=DEFAULT_MATH_REPO)
    p.add_argument("--math-revision", default=DEFAULT_MATH_REV)
    p.add_argument("--dev200", type=Path, default=_REPO_ROOT / "eval" / "dev200.jsonl")
    p.add_argument("--dev200-sha256", default=None, help="Expected SHA-256 of dev200 JSONL (defaults to frozen digest in production).")
    p.add_argument("--dev200-n", type=int, default=None, help="Expected row count of dev200 JSONL (defaults to 200 in production).")
    p.add_argument("--confirm-ids", type=Path, default=_REPO_ROOT / "colab" / "ckpt" / "pool" / "confirm_ids.json")
    p.add_argument("--confirm-source-jsonl", type=Path, default=None, help="Offline test-split fixture for confirmation reconstruction.")
    p.add_argument("--allow-small-confirm-fixture", action="store_true", help="Allow n != 1000 only with --confirm-source-jsonl.")
    p.add_argument("--dev-fresh", type=Path, required=True, help="Path to frozen dev-fresh JSONL (required; fails closed if missing).")
    p.add_argument("--dev-fresh-manifest", type=Path, default=None, help="Path to independently frozen dev-fresh JSON manifest.")
    p.add_argument("--dev-fresh-sha256", default=None, help="Optional cross-check SHA-256 digest of dev-fresh JSONL (must match frozen binding in production).")
    p.add_argument("--dev-fresh-n", type=int, default=None, help="Optional cross-check row count of dev-fresh JSONL (must match frozen binding in production).")
    p.add_argument("--allow-small-dev-fixture", action="store_true", help="Offline fixture testing only; marks production_ready=false.")
    p.add_argument("--existing-pool", type=Path, default=_REPO_ROOT / "colab" / "ckpt" / "pool" / "pool.jsonl")
    p.add_argument("--existing-self-items", type=Path, default=None, help="Optional JSONL to exclude exact (id, reply) duplicates from existing_pool_subset.jsonl.")
    p.add_argument("--fixtures", type=Path, default=_REPO_ROOT / "colab" / "grader_fixtures.jsonl")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--model-revision", default=DEFAULT_MODEL_REV)
    p.add_argument("--allow-mock-tokenizer", action="store_true", help="Offline fixture testing only; marks production_ready=false.")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    p.add_argument("--min-reasoning-chars", type=int, default=DEFAULT_MIN_REASONING_CHARS)
    p.add_argument("--min-reasoning-words", type=int, default=DEFAULT_MIN_REASONING_WORDS)
    p.add_argument("--rel-tol", type=float, default=DEFAULT_REL_TOL)
    p.add_argument("--ngram-size", type=int, default=DEFAULT_NGRAM_SIZE)
    p.add_argument("--subset-sizes", default=",".join(str(x) for x in DEFAULT_SUBSET_SIZES))
    p.add_argument("--audit-n", type=int, default=DEFAULT_AUDIT_N)
    p.add_argument("--audit-signoff", type=Path, default=None, help="JSON sign-off proving completion of the 30-example reasoning audit.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--swarmh-bin", type=Path, default=None)
    p.add_argument("--skip-swarmh-check", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    subset_sizes = [int(x.strip()) for x in args.subset_sizes.split(",") if x.strip()]
    manifest = run_pipeline(
        out_dir=args.out_dir,
        input_jsonl=args.input_jsonl,
        openmath_repo=args.openmath_repo,
        openmath_revision=args.openmath_revision,
        openmath_split=args.openmath_split,
        max_stream_rows=args.max_stream_rows,
        ref_jsonl=args.ref_jsonl,
        gsm8k_repo=args.gsm8k_repo,
        gsm8k_config=args.gsm8k_config,
        gsm8k_revision=args.gsm8k_revision,
        math_repo=args.math_repo,
        math_revision=args.math_revision,
        dev200_path=args.dev200,
        dev200_expected_sha256=args.dev200_sha256,
        dev200_expected_n=args.dev200_n,
        confirm_ids_path=args.confirm_ids,
        confirm_source_jsonl=args.confirm_source_jsonl,
        allow_small_confirm_fixture=args.allow_small_confirm_fixture,
        dev_fresh_path=args.dev_fresh,
        dev_fresh_manifest_path=args.dev_fresh_manifest,
        dev_fresh_expected_sha256=args.dev_fresh_sha256,
        dev_fresh_expected_n=args.dev_fresh_n,
        allow_small_dev_fixture=args.allow_small_dev_fixture,
        existing_pool_path=args.existing_pool,
        existing_self_items_path=args.existing_self_items,
        fixtures_path=args.fixtures,
        model_id=args.model_id,
        model_revision=args.model_revision,
        allow_mock_tokenizer=args.allow_mock_tokenizer,
        thinking=args.thinking,
        max_seq_len=args.max_seq_len,
        min_reasoning_chars=args.min_reasoning_chars,
        min_reasoning_words=args.min_reasoning_words,
        rel_tol=args.rel_tol,
        ngram_size=args.ngram_size,
        subset_sizes=subset_sizes,
        audit_n=args.audit_n,
        audit_signoff_path=args.audit_signoff,
        seed=args.seed,
        swarmh_bin=args.swarmh_bin,
        skip_swarmh_check=args.skip_swarmh_check,
        overwrite=args.overwrite,
    )
    print(json.dumps({
        "out_dir": str(args.out_dir),
        "production_ready": manifest["production_ready"],
        "deterministic_digest": manifest["deterministic_digest"],
        "unique_questions_kept": manifest["yield"]["unique_questions_kept"],
        "existing_pool_compatible_count": manifest["yield"]["existing_pool_compatible_count"],
        "reconciled": manifest["reconciliation"]["reconciled"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
