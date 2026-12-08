"""PHOTON and Vanilla Transformer configurations (frozen, hashable for jax.jit)."""

from __future__ import annotations

import math
from dataclasses import dataclass

CHUNKER_TYPES = ("concat", "pure_concat", "paper_concat", "mean", "attn_pool", "last_token")
BLOCK_TYPES = ("llama", "prelnorm_gelu")
CONVERTER_ALIGNMENTS = ("previous_parent", "predictive_parent")
FEEDBACK_MODES = ("none", "block_token", "block_latent")
L1_MODES = ("standard", "dual_same_phase", "staggered", "overlap_2c")


@dataclass(frozen=True)
class PhotonConfig:
    """Configuration for PHOTON hierarchical autoregressive models.

    All sequence-valued fields are normalized to tuples so the config is
    hashable and safe to pass as ``static_argnums`` to ``jax.jit``.
    """

    vocab_size: int = 32000
    num_levels: int = 2
    chunk_sizes: tuple[int, ...] | None = None
    hidden_sizes: tuple[int, ...] | None = None
    encoder_hidden_sizes: tuple[int, ...] | None = None
    decoder_hidden_sizes: tuple[int, ...] | None = None
    encoder_layers: tuple[int, ...] | None = None
    decoder_layers: tuple[int, ...] | None = None
    chunker_type: str = "concat"
    chunker_types: tuple[str, ...] | None = None
    converter_prefix_lengths: tuple[int, ...] | None = None
    recursive_loss_weight: float = 0.0
    converter_alignment: str = "previous_parent"
    feedback_mode: str = "none"
    block_type: str = "llama"
    rope_theta: float = 10000.0
    num_heads: int = 8
    num_kv_heads: int | None = None
    mlp_ratio: float = 4.0
    intermediate_size: int | None = None
    dropout: float = 0.0
    max_position_embeddings: int = 4096
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    l1_mode: str = "standard"
    l1_stream_dim: int | None = None
    l1_stream_heads: int | None = None
    l1_stream_intermediate_size: int | None = None
    l1_mid_prefix_length: int = 1

    @property
    def effective_kv_heads(self) -> int:
        return self.num_heads if self.num_kv_heads is None else self.num_kv_heads

    def __post_init__(self) -> None:
        L = self.num_levels
        chunk_sizes = (4,) * L if self.chunk_sizes is None else tuple(self.chunk_sizes)
        base_sizes = (
            (512,) * (L + 1) if self.hidden_sizes is None else tuple(self.hidden_sizes)
        )
        enc_sizes = (
            base_sizes
            if self.encoder_hidden_sizes is None
            else tuple(self.encoder_hidden_sizes)
        )
        dec_sizes = (
            base_sizes
            if self.decoder_hidden_sizes is None
            else tuple(self.decoder_hidden_sizes)
        )
        enc_layers = (2,) * L if self.encoder_layers is None else tuple(self.encoder_layers)
        dec_layers = (2,) * L if self.decoder_layers is None else tuple(self.decoder_layers)
        chunker_types = (
            (self.chunker_type,) * L
            if self.chunker_types is None
            else tuple(self.chunker_types)
        )
        prefix_lengths = (
            (2,) * L
            if self.converter_prefix_lengths is None
            else tuple(self.converter_prefix_lengths)
        )

        object.__setattr__(self, "chunk_sizes", chunk_sizes)
        object.__setattr__(self, "encoder_hidden_sizes", enc_sizes)
        object.__setattr__(self, "decoder_hidden_sizes", dec_sizes)
        object.__setattr__(self, "hidden_sizes", enc_sizes)
        object.__setattr__(self, "encoder_layers", enc_layers)
        object.__setattr__(self, "decoder_layers", dec_layers)
        object.__setattr__(self, "chunker_types", chunker_types)
        object.__setattr__(self, "converter_prefix_lengths", prefix_lengths)

        self._validate()

    def _validate(self) -> None:
        L = self.num_levels
        if L < 1:
            raise ValueError(f"num_levels must be >= 1, got {L}")
        if len(self.chunk_sizes) != L:
            raise ValueError(
                f"chunk_sizes must have length {L}, got {len(self.chunk_sizes)}"
            )
        for name, sizes in (
            ("encoder_hidden_sizes", self.encoder_hidden_sizes),
            ("decoder_hidden_sizes", self.decoder_hidden_sizes),
        ):
            if len(sizes) != L + 1:
                raise ValueError(
                    f"{name} must have length {L + 1}, got {len(sizes)}"
                )
        for l in range(1, L + 1):
            if self.encoder_hidden_sizes[l] != self.decoder_hidden_sizes[l]:
                raise ValueError(
                    f"encoder/decoder dimensions must match at latent level {l} "
                    f"({self.encoder_hidden_sizes[l]} != {self.decoder_hidden_sizes[l]})"
                )
        if len(self.encoder_layers) != L:
            raise ValueError(f"encoder_layers must have length {L}")
        if len(self.decoder_layers) != L:
            raise ValueError(f"decoder_layers must have length {L}")
        if len(self.converter_prefix_lengths) != L:
            raise ValueError(f"converter_prefix_lengths must have length {L}")
        if len(self.chunker_types) != L:
            raise ValueError(f"chunker_types must have length {L}")
        for ctype in self.chunker_types:
            if ctype not in CHUNKER_TYPES:
                raise ValueError(f"unknown chunker type: {ctype}")
        for l, ctype in enumerate(self.chunker_types):
            if ctype == "pure_concat":
                mult = 2 if (l == 0 and self.l1_mode == "overlap_2c") else 1
                need = mult * self.chunk_sizes[l] * self.encoder_hidden_sizes[l]
                out_expected = (
                    self.l1_stream_dim
                    if (l == 0 and self.l1_mode in ("dual_same_phase", "staggered") and self.l1_stream_dim is not None)
                    else self.encoder_hidden_sizes[l + 1]
                )
                if out_expected != need:
                    raise ValueError(
                        f"pure_concat at level {l} requires encoder stream dim == {need}, got {out_expected}"
                    )
        if self.l1_mode not in L1_MODES:
            raise ValueError(f"unknown l1_mode: {self.l1_mode!r}; expected one of {L1_MODES}")
        if self.l1_mode != "standard":
            if L != 1 or self.chunk_sizes[0] < 4 or self.chunk_sizes[0] % 2 != 0:
                raise ValueError(
                    "l1_mode != 'standard' requires num_levels == 1 and an even chunk_sizes[0] >= 4"
                )
            if self.l1_mode in ("dual_same_phase", "staggered"):
                if self.l1_stream_dim is None or self.encoder_hidden_sizes[1] != 2 * self.l1_stream_dim:
                    raise ValueError(
                        "dual_same_phase/staggered requires l1_stream_dim and encoder_hidden_sizes[1] == 2 * l1_stream_dim"
                    )
                sh = self.l1_stream_heads or self.num_heads
                if self.l1_stream_dim % sh != 0:
                    raise ValueError(
                        f"l1_stream_dim={self.l1_stream_dim} must be divisible by stream heads={sh}"
                    )
                if self.block_type == "llama" and (self.l1_stream_dim // sh) % 2 != 0:
                    raise ValueError("l1 stream head_dim must be even for RoPE")
                if self.l1_mode == "staggered" and self.l1_mid_prefix_length < 1:
                    raise ValueError("l1_mid_prefix_length must be >= 1 for staggered mode")
            elif self.chunker_types[0] not in ("concat", "paper_concat", "pure_concat"):
                raise ValueError("overlap_2c requires concat/paper_concat/pure_concat at level 0")
        enc_block_dims = (
            {self.effective_l1_stream_dim}
            if self.l1_mode in ("dual_same_phase", "staggered")
            else set(self.encoder_hidden_sizes[1:])
        )
        block_dims = enc_block_dims | set(self.decoder_hidden_sizes[:L])
        for d in block_dims:
            heads = (
                self.effective_l1_stream_heads
                if (self.l1_mode in ("dual_same_phase", "staggered") and d == self.effective_l1_stream_dim)
                else self.num_heads
            )
            if d % heads != 0:
                raise ValueError(
                    f"hidden size {d} is not divisible by num_heads={heads}"
                )
        if self.num_kv_heads is not None:
            if not (1 <= self.num_kv_heads <= self.num_heads):
                raise ValueError(
                    f"num_kv_heads={self.num_kv_heads} must be in [1, {self.num_heads}]"
                )
            if self.num_heads % self.num_kv_heads != 0:
                raise ValueError(
                    f"num_heads={self.num_heads} must be divisible by num_kv_heads={self.num_kv_heads}"
                )
        if self.block_type not in BLOCK_TYPES:
            raise ValueError(f"unknown block_type: {self.block_type}")
        if self.block_type == "llama":
            for d in block_dims:
                heads = (
                    self.effective_l1_stream_heads
                    if (self.l1_mode in ("dual_same_phase", "staggered") and d == self.effective_l1_stream_dim)
                    else self.num_heads
                )
                if (d // heads) % 2 != 0:
                    raise ValueError(
                        f"head dim {d // heads} must be even for RoPE "
                        f"(hidden size {d}, num_heads={heads})"
                    )
        for c in self.chunk_sizes:
            if c < 2:
                raise ValueError("each chunk size must be >= 2")
        for r in self.converter_prefix_lengths:
            if r < 1:
                raise ValueError("each converter prefix length must be >= 1")
        if self.recursive_loss_weight < 0:
            raise ValueError("recursive_loss_weight must be >= 0")
        if self.converter_alignment not in CONVERTER_ALIGNMENTS:
            raise ValueError(
                f"unknown converter_alignment: {self.converter_alignment!r}; "
                f"expected one of {CONVERTER_ALIGNMENTS}"
            )
        if self.feedback_mode not in FEEDBACK_MODES:
            raise ValueError(
                f"unknown feedback_mode: {self.feedback_mode!r}; "
                f"expected one of {FEEDBACK_MODES}"
            )
        if self.feedback_mode != "none":
            if self.num_levels != 2 or self.converter_alignment != "predictive_parent":
                raise ValueError(
                    f"feedback_mode={self.feedback_mode!r} requires num_levels == 2 "
                    "and converter_alignment == 'predictive_parent'"
                )
        if self.intermediate_size is not None and self.intermediate_size < 1:
            raise ValueError("intermediate_size must be >= 1 when given")
        if self.tie_word_embeddings and (
            self.decoder_hidden_sizes[0] != self.encoder_hidden_sizes[0]
        ):
            raise ValueError(
                "tie_word_embeddings requires decoder_hidden_sizes[0] == "
                "encoder_hidden_sizes[0]; set tie_word_embeddings=False for "
                "asymmetric dimensions"
            )

    @property
    def needs_decoder_embedder(self) -> bool:
        return self.decoder_hidden_sizes[0] != self.encoder_hidden_sizes[0]

    @property
    def effective_l1_stream_dim(self) -> int:
        if self.l1_mode in ("dual_same_phase", "staggered"):
            assert self.l1_stream_dim is not None
            return self.l1_stream_dim
        return self.encoder_hidden_sizes[1]

    @property
    def effective_l1_stream_heads(self) -> int:
        if self.l1_mode in ("dual_same_phase", "staggered") and self.l1_stream_heads is not None:
            return self.l1_stream_heads
        return self.num_heads

    @property
    def effective_l1_stream_intermediate(self) -> int | None:
        if self.l1_mode in ("dual_same_phase", "staggered"):
            return self.l1_stream_intermediate_size
        return self.intermediate_size

    def decoder_chunk_slots(self, level: int = 0) -> int:
        extra = self.l1_mid_prefix_length if (level == 0 and self.l1_mode == "staggered") else 0
        return self.converter_prefix_lengths[level] + self.chunk_sizes[level] - 1 + extra

    @property
    def total_compression(self) -> int:
        return math.prod(self.chunk_sizes)

    def max_stream_length(self, level: int) -> int:
        return self.max_position_embeddings // math.prod(self.chunk_sizes[:level])

    @classmethod
    def tiny(cls, **overrides) -> "PhotonConfig":
        base = dict(
            vocab_size=50257,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(256, 384, 512),
            decoder_hidden_sizes=(256, 384, 512),
            encoder_layers=(2, 2),
            decoder_layers=(4, 2),
            chunker_types=("concat", "concat"),
            converter_prefix_lengths=(2, 2),
            num_heads=8,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def _paper_size(
        cls, token_dim: int, width: int, ffn: int, layers: int, **overrides
    ) -> "PhotonConfig":
        base = dict(
            vocab_size=32000,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(token_dim, width, width),
            decoder_hidden_sizes=(width, width, width),
            encoder_layers=(layers, layers),
            decoder_layers=(layers, layers),
            chunker_types=("pure_concat", "paper_concat"),
            converter_prefix_lengths=(2, 2),
            num_heads=32,
            intermediate_size=ffn,
            recursive_loss_weight=0.0,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def paper_600m(cls, **overrides) -> "PhotonConfig":
        return cls._paper_size(416, 1664, 4096, 4, **overrides)

    @classmethod
    def paper_900m(cls, **overrides) -> "PhotonConfig":
        return cls._paper_size(448, 1792, 4608, 5, **overrides)

    @classmethod
    def paper_1200m(cls, **overrides) -> "PhotonConfig":
        return cls._paper_size(480, 1920, 5120, 6, **overrides)

    @classmethod
    def tpu_600m(cls, **overrides) -> "PhotonConfig":
        """TPU-MXU-aligned ~600M preset (width 1536, head_dim 128, 12 heads)."""
        base = dict(
            vocab_size=32000,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(384, 1536, 1536),
            decoder_hidden_sizes=(1536, 1536, 1536),
            encoder_layers=(4, 4),
            decoder_layers=(4, 4),
            chunker_types=("pure_concat", "paper_concat"),
            converter_prefix_lengths=(2, 2),
            num_heads=12,
            intermediate_size=4096,
            recursive_loss_weight=0.0,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def nano_30m(cls, **overrides) -> "PhotonConfig":
        """NanoPHOTON M1 preset (~26M params with vocab_size=4096, L=2, C=(4,4))."""
        base = dict(
            vocab_size=4096,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(96, 384, 384),
            decoder_hidden_sizes=(384, 384, 384),
            encoder_layers=(3, 3),
            decoder_layers=(3, 3),
            chunker_types=("pure_concat", "paper_concat"),
            converter_prefix_lengths=(2, 2),
            num_heads=6,
            intermediate_size=1024,
            recursive_loss_weight=0.0,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )
        base.update(overrides)
        return cls(**base)


@dataclass(frozen=True)
class VanillaConfig:
    """Matched flat decoder-only Transformer baseline configuration."""

    vocab_size: int = 32000
    hidden_size: int = 512
    num_layers: int = 8
    num_heads: int = 8
    mlp_ratio: float = 4.0
    intermediate_size: int | None = None
    dropout: float = 0.0
    block_type: str = "llama"
    rope_theta: float = 10000.0
    max_position_embeddings: int = 4096
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    window_size: int | None = None
    num_kv_heads: int | None = None

    @property
    def effective_kv_heads(self) -> int:
        return self.num_heads if self.num_kv_heads is None else self.num_kv_heads

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"hidden_size={self.hidden_size} not divisible by num_heads={self.num_heads}"
            )
        if self.num_kv_heads is not None:
            if not (1 <= self.num_kv_heads <= self.num_heads):
                raise ValueError(
                    f"num_kv_heads={self.num_kv_heads} must be in [1, {self.num_heads}]"
                )
            if self.num_heads % self.num_kv_heads != 0:
                raise ValueError(
                    f"num_heads={self.num_heads} must be divisible by num_kv_heads={self.num_kv_heads}"
                )
        if self.block_type not in BLOCK_TYPES:
            raise ValueError(f"unknown block_type: {self.block_type}")
        if self.block_type == "llama" and (self.hidden_size // self.num_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.window_size is not None and self.window_size < 1:
            raise ValueError(f"window_size must be >= 1 when set, got {self.window_size}")

    @classmethod
    def tiny(cls, **overrides) -> "VanillaConfig":
        base = dict(
            vocab_size=50257,
            hidden_size=384,
            num_layers=10,
            num_heads=8,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def paper_600m(cls, **overrides) -> "VanillaConfig":
        base = dict(
            vocab_size=32000,
            hidden_size=1664,
            num_layers=16,
            num_heads=32,
            intermediate_size=4096,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def tpu_600m(cls, **overrides) -> "VanillaConfig":
        base = dict(
            vocab_size=32000,
            hidden_size=1536,
            num_layers=16,
            num_heads=12,
            intermediate_size=4096,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def nano_30m(cls, **overrides) -> "VanillaConfig":
        """Matched NanoVanilla M1 preset (~26.2M params, 13 layers, vocab_size=4096)."""
        base = dict(
            vocab_size=4096,
            hidden_size=384,
            num_layers=13,
            num_heads=6,
            intermediate_size=1024,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )
        base.update(overrides)
        return cls(**base)
