"""MEDHA configuration dataclasses and YAML loader."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional
import yaml


@dataclass
class MedhaConfig:
    """Model architecture configuration for MEDHA."""

    name: str = "medha-30m"
    vocab_size: int = 8192
    hidden_dim: int = 384
    num_layers: int = 8
    num_heads: int = 6
    num_kv_heads: int = 6
    intermediate_dim: int = 1024
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1.0e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    init_std: float = 0.02
    gradient_checkpointing: bool = False
    qk_norm: bool = False
    rope_scaling_type: Optional[str] = None
    rope_scaling_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_kv_heads ({self.num_kv_heads})"
            )
        if self.rope_scaling_type not in (None, "ntk", "yarn"):
            raise ValueError(
                f"rope_scaling_type must be None, 'ntk', or 'yarn', got {self.rope_scaling_type!r}"
            )
        if self.rope_scaling_factor < 1.0:
            raise ValueError(
                f"rope_scaling_factor must be >= 1.0, got {self.rope_scaling_factor}"
            )

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MedhaConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class TokenizerConfig:
    """Tokenizer configuration for MEDHA."""

    type: str = "medha-bpe"
    vocab_size: int = 8192
    min_frequency: int = 2
    special_tokens: List[str] = field(
        default_factory=lambda: ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]
    )


@dataclass
class TrainingConfig:
    """Training hyperparameters for MEDHA."""

    seed: int = 42
    batch_size: int = 8
    gradient_accumulation_steps: int = 2
    learning_rate: float = 3.0e-4
    min_learning_rate: float = 3.0e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 20
    max_steps: int = 100
    log_interval: int = 10
    save_interval: int = 50
    eval_interval: int = 50
    dtype: str = "float32"
    checkpoint_dir: str = "experiments/medha_30m/checkpoints"


@dataclass
class FullConfig:
    """Top-level configuration bundle."""

    model: MedhaConfig
    tokenizer: TokenizerConfig
    training: TrainingConfig


def load_config(path: str | Path) -> FullConfig:
    """Load MEDHA YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return FullConfig(
        model=MedhaConfig.from_dict(raw.get("model", {})),
        tokenizer=TokenizerConfig(**raw.get("tokenizer", {})),
        training=TrainingConfig(**raw.get("training", {})),
    )
