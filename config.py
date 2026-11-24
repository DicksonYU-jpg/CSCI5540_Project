"""Editable evaluator defaults; stdlib only, with no filesystem or ML access.

Edit these defaults, or call evaluator.run(EvalConfig(...)) with overrides.
The protocol always uses batch size 1: each item/condition gets a fresh cache
and a paired seed. Batching is deliberately not a configurable setting.
"""

from dataclasses import dataclass
import math
from typing import Literal, get_args


@dataclass(frozen=True)
class EvalConfig:
    # Local checkpoints and output. Empty model_paths discovers models_dir.
    model_paths: tuple[str, ...] = ()
    models_dir: str = "./model"
    output_root: str = "./output"
    output: str | None = None  # Exact exclusive run directory; None uses root/mode-UTC.
    # (checkpoint path, method) overrides; safe single directory names only.
    model_methods: tuple[tuple[str, str], ...] = ()
    dataset_dir: str | None = None  # Native save_to_disk task dirs; None uses HF cache.

    # Quality selection. None means all remaining test items per benchmark from offset.
    mode: Literal["quality", "performance"] = "quality"
    tasks: tuple[Literal["tinyMMLU", "tinyGSM8k"], ...] = ("tinyMMLU", "tinyGSM8k")
    conditions: tuple[Literal["native", "kivi"], ...] = ("native", "kivi")
    offset: int = 0
    limit_num_questions: int | None = None

    # Thinking and sampling (budget includes thinking and final answer).
    thinking: bool = True
    max_new_tokens: int = 16384
    greedy: bool = False
    temperature: float = .6
    top_p: float = .95
    top_k: int = 20
    min_p: float = 0.
    seed: int = 42  # Seed + paired item ordinal; backend affects reproducibility.
    # Quality only: absolute cache lengths after an actual decode update.
    # Prefill is always measured separately; () disables decode milestones.
    cache_snapshot_lengths: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)

    # Runtime; attention is explicit with no fallback.
    device: Literal["auto", "cpu", "cuda"] = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    attention: Literal["eager", "sdpa"] = "eager"

    # Reference KIVI cache.
    key_bits: Literal[2, 4] = 2
    value_bits: Literal[2, 4] = 2
    group_size: int = 32
    residual_length: int = 128

    # Performance only: fixed input/output lengths, warmups per condition,
    # then measured repeats. These do not change the batch size 1 invariant.
    prompt_tokens: int = 256
    decode_tokens: int = 32
    repeats: int = 3
    warmup_count: int = 1

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Reject invalid settings before imports, filesystem access or output."""
        for name in ("models_dir", "output_root", "output", "dataset_dir"):
            value = getattr(self, name)
            if value is None and name in ("output", "dataset_dir"):
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty path string")
        if (not isinstance(self.model_paths, tuple)
                or any(not isinstance(p, str) or not p.strip() for p in self.model_paths)):
            raise ValueError("model_paths must be a tuple of nonempty path strings")
        if len(set(self.model_paths)) != len(self.model_paths):
            raise ValueError("model_paths must be distinct")
        if (not isinstance(self.model_methods, tuple)
                or any(not isinstance(pair, tuple) or len(pair) != 2
                       or any(not isinstance(v, str) or not v.strip() for v in pair)
                       for pair in self.model_methods)):
            raise ValueError("model_methods must contain (checkpoint path, method) tuples")
        for name in ("mode", "device", "dtype", "attention", "key_bits", "value_bits"):
            choices = get_args(EvalConfig.__annotations__[name])
            value = getattr(self, name)
            if value not in choices or type(value) is not type(choices[0]):
                raise ValueError(f"{name} must be one of {choices}")
        for name in ("tasks", "conditions"):
            choices = get_args(get_args(EvalConfig.__annotations__[name])[0])
            values = getattr(self, name)
            if (not isinstance(values, tuple) or not values
                    or any(not isinstance(v, str) or v not in choices for v in values)):
                raise ValueError(f"{name} must be a nonempty tuple chosen from {choices}")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicates")
        for name in ("thinking", "greedy"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a bool")
        for name in ("offset", "limit_num_questions", "max_new_tokens", "top_k", "seed", "group_size",
                     "residual_length", "prompt_tokens", "decode_tokens", "repeats", "warmup_count"):
            value = getattr(self, name)
            if name == "limit_num_questions" and value is None:
                continue
            minimum = 0 if name in ("offset", "top_k", "seed", "warmup_count") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}"
                                 + (" or None for the full test selection" if name == "limit_num_questions" else ""))
        if self.residual_length % self.group_size:
            raise ValueError("residual_length must be a multiple of group_size")
        lengths = self.cache_snapshot_lengths
        if (not isinstance(lengths, tuple)
                or any(type(n) is not int or n <= 0 for n in lengths)
                or tuple(sorted(set(lengths))) != lengths):
            raise ValueError("cache_snapshot_lengths must be a strictly increasing tuple of positive integers")
        for name in ("temperature", "top_p", "min_p"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if not (value > 0 if name == "temperature" else
                    0 < value <= 1 if name == "top_p" else 0 <= value <= 1):
                raise ValueError(f"{name} must be " +
                                 ("> 0" if name == "temperature" else
                                  "in (0, 1]" if name == "top_p" else "in [0, 1]"))
