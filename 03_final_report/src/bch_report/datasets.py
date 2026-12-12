"""Dataset Loaders & Exact Graders for the CSCI5540 Final Report.

Supports:
  1. WikiText-2 (`Salesforce/wikitext` wikitext-2-raw-v1 OR `mindchain/wikitext2`)
     - Calibration split: train split, default 35 chunks x 2048 tokens
     - Evaluation split:  test split, default 100 chunks x 2048 tokens (or configurable)
  2. AIME 2026 (`MathArena/aime_2026`) — exact integer [0, 999] extractor & grader
  3. GPQA-Diamond (`fingertap/GPQA-Diamond`) — exact A/B/C/D extractor & grader
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import torch


def load_wikitext_chunks(
    tokenizer: Any,
    *,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: Optional[str] = "wikitext-2-raw-v1",
    split: str = "train",
    num_chunks: int = 35,
    seq_len: int = 2048,
    min_tokens: Optional[int] = None,
) -> List[torch.Tensor]:
    """Load non-overlapping fixed-length token chunks from WikiText-2.

    Supports both `Salesforce/wikitext` (with config `wikitext-2-raw-v1`) and
    `mindchain/wikitext2` (no config needed).
    """
    from datasets import load_dataset

    if "mindchain" in dataset_name:
        ds = load_dataset(dataset_name, split=split)
    else:
        ds = load_dataset(dataset_name, dataset_config or "wikitext-2-raw-v1", split=split)

    # Concatenate non-empty text lines cleanly until we have enough tokens
    needed = num_chunks * seq_len + 64
    token_buf: List[int] = []
    text_key = "text" if "text" in ds.column_names else ds.column_names[0]

    for row in ds:
        txt = (row[text_key] or "").strip()
        if not txt:
            continue
        ids = tokenizer.encode(txt + "\n", add_special_tokens=False)
        token_buf.extend(ids)
        if len(token_buf) >= needed:
            break

    chunks: List[torch.Tensor] = []
    for i in range(num_chunks):
        start = i * seq_len
        end = start + seq_len
        if end > len(token_buf):
            break
        chunks.append(torch.tensor(token_buf[start:end], dtype=torch.long))

    if not chunks:
        raise RuntimeError(
            f"Could not build any {seq_len}-token chunks from {dataset_name} ({split}); got {len(token_buf)} tokens."
        )
    if min_tokens is not None and len(chunks) * seq_len < min_tokens:
        raise RuntimeError(f"Requested at least {min_tokens} tokens, got {len(chunks) * seq_len}")
    return chunks


# ---------------------------------------------------------------------------
# AIME 2026 (`MathArena/aime_2026`)
# ---------------------------------------------------------------------------

def load_aime_2026(split: str = "train", max_items: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load `MathArena/aime_2026` problems."""
    from datasets import load_dataset

    ds = load_dataset("MathArena/aime_2026", split=split)
    items: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        if max_items is not None and len(items) >= max_items:
            break
        problem = str(row.get("problem") or row.get("question") or row.get("prompt") or "").strip()
        answer = str(row.get("answer") or row.get("solution") or row.get("target") or "").strip()
        items.append(
            {
                "id": str(row.get("id", f"aime2026_{i:03d}")),
                "benchmark": "aime_2026",
                "problem": problem,
                "gold": normalize_aime_answer(answer),
            }
        )
    return items


def format_aime_prompt(problem: str) -> str:
    return (
        "Solve the following AIME mathematics competition problem carefully step by step. "
        "The final answer is a non-negative integer between 0 and 999. "
        "Put your final integer answer inside \\boxed{}.\n\n"
        f"Problem:\n{problem}\n"
    )


def normalize_aime_answer(raw: str) -> Optional[str]:
    s = str(raw).strip()
    m = re.search(r"-?\d+", s)
    if not m:
        return None
    val = int(m.group(0))
    if 0 <= val <= 999:
        return str(val)
    return str(val)


def extract_aime_prediction(response: str) -> Optional[str]:
    """Extract final integer answer from model response (prioritizing \\boxed{...})."""
    if not response:
        return None
    # 1. Last \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", response)
    for cand in reversed(boxed):
        ans = normalize_aime_answer(cand)
        if ans is not None:
            return ans
    # 2. Explicit 'final answer is ...'
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?\s*(\d{1,3})\b", response, flags=re.I)
    if m:
        return normalize_aime_answer(m[-1])
    # 3. Fallback: last standalone 1-3 digit integer
    nums = re.findall(r"\b(\d{1,3})\b", response)
    if nums:
        return normalize_aime_answer(nums[-1])
    return None


def grade_aime(response: str, gold: Optional[str]) -> Tuple[Optional[str], bool]:
    pred = extract_aime_prediction(response)
    if pred is None or gold is None:
        return pred, False
    return pred, (int(pred) == int(gold))


# ---------------------------------------------------------------------------
# GPQA-Diamond (`fingertap/GPQA-Diamond`)
# ---------------------------------------------------------------------------

def load_gpqa_diamond(split: str = "test", max_items: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load `fingertap/GPQA-Diamond` multiple-choice questions."""
    from datasets import load_dataset

    try:
        ds = load_dataset("fingertap/GPQA-Diamond", split=split)
    except Exception:
        ds = load_dataset("fingertap/GPQA-Diamond", split="train")

    items: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        if max_items is not None and len(items) >= max_items:
            break
        q = str(row.get("question") or row.get("Question") or row.get("prompt") or "").strip()
        ans = str(row.get("answer") or row.get("Answer") or row.get("label") or "").strip().upper()
        # Normalize single letter A/B/C/D
        m = re.search(r"\b([A-D])\b", ans)
        gold = m.group(1) if m else (ans[:1] if ans[:1] in "ABCD" else None)
        items.append(
            {
                "id": str(row.get("id", f"gpqa_{i:03d}")),
                "benchmark": "gpqa_diamond",
                "problem": q,
                "gold": gold,
            }
        )
    return items


def format_gpqa_prompt(question: str) -> str:
    return (
        "Answer the following graduate-level science multiple-choice question carefully. "
        "Reason step by step, then provide your final choice letter (A, B, C, or D) "
        "in the format: Final Answer: \\boxed{X}.\n\n"
        f"{question}\n"
    )


def extract_gpqa_prediction(response: str) -> Optional[str]:
    if not response:
        return None
    # 1. \boxed{A}..D
    boxed = re.findall(r"\\boxed\{\s*\(?([A-D])\)?\s*\}", response, flags=re.I)
    if boxed:
        return boxed[-1].upper()
    # 2. Final Answer / Answer: (X)
    m = re.findall(r"(?:final\s+answer|answer|choice)\s*(?:is|:)\s*\**\(?([A-D])\)?\**\b", response, flags=re.I)
    if m:
        return m[-1].upper()
    # 3. Standalone letter on last non-empty line
    for line in reversed(response.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        m2 = re.match(r"^\(?([A-D])\)?\.?$", stripped, flags=re.I)
        if m2:
            return m2.group(1).upper()
        break
    return None


def grade_gpqa(response: str, gold: Optional[str]) -> Tuple[Optional[str], bool]:
    pred = extract_gpqa_prediction(response)
    if pred is None or gold is None:
        return pred, False
    return pred, (pred.upper() == gold.upper())
