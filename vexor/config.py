"""Model configuration for VEXOR."""

from dataclasses import dataclass


@dataclass
class VexorConfig:
    """Configuration for the VEXOR transformer language model."""

    vocab_size: int = 16384
    d_model: int = 640
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    ffn_hidden: int = 1728
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        assert self.vocab_size > 0, "vocab_size must be positive"
        assert self.d_model > 0, "d_model must be positive"
        assert self.n_layers > 0, "n_layers must be positive"
        assert self.n_heads > 0, "n_heads must be positive"
        assert self.n_kv_heads > 0, "n_kv_heads must be positive"
        assert self.ffn_hidden > 0, "ffn_hidden must be positive"
        assert self.max_seq_len > 0, "max_seq_len must be positive"
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert self.head_dim % 2 == 0, "head_dim must be even for RoPE"

    @property
    def head_dim(self) -> int:
        """Dimension of each attention head."""
        return self.d_model // self.n_heads

    @classmethod
    def tiny(cls) -> "VexorConfig":
        """Return a tiny configuration suitable for fast CPU unit tests."""
        return cls(
            vocab_size=512,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            ffn_hidden=176,
            max_seq_len=64,
        )
