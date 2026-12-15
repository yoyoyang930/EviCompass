"""Frozen manuscript defaults and explicit engineering choices."""
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path


@dataclass(frozen=True)
class Config:
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    seed: int = 17
    levels: int = 3
    localization_bins: int = 8
    local_lengths: tuple = (32, 64, 128)
    rotation_orders: tuple = (0.0, 0.5, 1.0, 1.25)
    min_points: int = 16
    max_calls: int = 2
    max_new_raw: int = 128
    max_returned: int = 128
    initial_cells: int = 8
    # Fixed public grid stride, not a hidden event annotation.
    grid_stride: int = 32
    # The paper specifies a finite menu but not its size. Zero enumerates all.
    max_action_candidates: int = 32
    tokens_per_branch: int = 12
    adapter_width: int = 64
    adapter_heads: int = 4
    adapter_layers: int = 2
    adapter_ff: int = 128
    lora_rank: int = 4
    lora_alpha: float = 8.0
    evidence_weight: float = 0.2
    fact_weight: float = 0.2
    cost_weight: float = 0.05
    call_cost: float = 0.5
    evidence_steps: int = 384
    policy_steps: int = 96
    batch_size: int = 4
    lora_lr: float = 2e-4
    adapter_lr: float = 1e-3
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    grad_clip: float = 1.0
    evidence_warmup: int = 20
    policy_warmup: int = 8
    lr_final_ratio: float = 0.1
    confidence_floor: float = 0.05
    probability_floor: float = 1e-6
    denominator_epsilon: float = 1e-12
    tie_tolerance: float = 1e-6
    max_answer_tokens: int = 256
    max_context_tokens: int = 16384
    teacher_depth: int = 2
    aggregation_rounds: int = 1
    record_initial_answer: bool = False

    def __post_init__(self):
        positive = ("levels", "localization_bins", "min_points", "initial_cells",
                    "grid_stride", "tokens_per_branch", "adapter_width", "adapter_heads",
                    "adapter_layers", "adapter_ff", "lora_rank", "batch_size")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("max_calls", "max_new_raw", "max_returned", "evidence_steps", "policy_steps", "max_action_candidates"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.adapter_width % self.adapter_heads:
            raise ValueError("adapter_width must be divisible by adapter_heads")
        if not self.local_lengths or min(self.local_lengths) < self.min_points:
            raise ValueError("local_lengths must satisfy min_points")
        if not self.rotation_orders:
            raise ValueError("rotation_orders cannot be empty")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path=None):
        if path is None:
            return cls()
        values = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        for key in ("local_lengths", "rotation_orders"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)
