"""Configuration dataclasses for independently trained PHOTON-JP checkpoints."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class PhotonJPMoEConfig:
    """DeepSeek-V3 style fine-grained MoE configuration."""

    enabled: bool = True
    n_routed_experts: int = 96
    n_shared_experts: int = 1
    top_k: int = 4
    expert_inter_size: int = 128
    shared_inter_size: int | None = None
    score_func: Literal["sigmoid", "softmax"] = "sigmoid"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    bias_update_rate: float = 0.002
    bias_controller: str = "pid"
    pid_kp: float = 1.0
    pid_ki: float = 0.05
    pid_kd: float = 0.2
    bias_clip: float = 2.0
    seq_aux_loss_weight: float = 1e-4
    router_z_loss_weight: float = 1e-3
    n_groups: int = 1
    topk_groups: int = 1
    capacity_factor: float | None = None

    def __post_init__(self) -> None:
        if self.shared_inter_size is None:
            object.__setattr__(self, "shared_inter_size", self.expert_inter_size)
        if self.n_groups > 1 and self.n_routed_experts % self.n_groups != 0:
            raise ValueError("n_routed_experts must be divisible by n_groups")
        if self.top_k > self.n_routed_experts:
            raise ValueError("top_k cannot exceed n_routed_experts")


@dataclass(frozen=True)
class PhotonJPAttentionConfig:
    """GQA or MLA attention configuration for a single stack."""

    kind: Literal["gqa", "mla"] = "gqa"
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int | None = None
    mla_q_lora_rank: int | None = None
    mla_kv_lora_rank: int = 256
    mla_qk_nope_head_dim: int = 96
    mla_qk_rope_head_dim: int = 32
    mla_v_head_dim: int = 96
    qk_norm: bool = True
    pos: Literal["rope", "nope"] = "rope"
    rope_theta: float = 500000.0
    rope_partial: float = 1.0
    window: int | None = None
    block: int | None = None
    attn_sink: bool = False
    output_gate: bool = True
    softmax_scale: float | None = None
    dropout: float = 0.0

    def resolve_head_dim(self, d_model: int) -> int:
        if self.kind == "mla":
            return self.mla_qk_nope_head_dim + self.mla_qk_rope_head_dim
        return self.head_dim or (d_model // self.n_heads)

    def resolve_v_head_dim(self, d_model: int) -> int:
        if self.kind == "mla":
            return self.mla_v_head_dim
        return self.resolve_head_dim(d_model)

    def resolve_rot_dim(self, d_model: int) -> int:
        if self.pos == "nope":
            return 0
        if self.kind == "mla":
            return int(self.mla_qk_rope_head_dim)
        hd = self.resolve_head_dim(d_model)
        rot = int(hd * self.rope_partial)
        return rot - (rot % 2)


@dataclass(frozen=True)
class PhotonJPStackConfig:
    """Transformer stack (encoder or decoder) configuration."""

    d_model: int = 512
    n_layers: int = 6
    ffn_inter_size: int = 1408
    n_dense_layers: int = 1
    attention: PhotonJPAttentionConfig = field(default_factory=PhotonJPAttentionConfig)
    moe: PhotonJPMoEConfig = field(default_factory=PhotonJPMoEConfig)
    norm_eps: float = 1e-6
    scale_residual_init: bool = True
    learned_residual_scale: bool = True
    full_attn_every: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.attention, dict):
            known = {f.name for f in fields(PhotonJPAttentionConfig)}
            object.__setattr__(
                self,
                "attention",
                PhotonJPAttentionConfig(
                    **{k: v for k, v in self.attention.items() if k in known}
                ),
            )
        if isinstance(self.moe, dict):
            known = {f.name for f in fields(PhotonJPMoEConfig)}
            object.__setattr__(
                self,
                "moe",
                PhotonJPMoEConfig(**{k: v for k, v in self.moe.items() if k in known}),
            )


@dataclass(frozen=True)
class PhotonJPLevelConfig:
    """One hierarchy level of a PHOTON-JP checkpoint."""

    chunk_size: int = 4
    converter_width: int = 4
    converter_kernel: int = 3
    chunker: Literal["concat", "conv", "attnpool"] = "concat"
    encoder: PhotonJPStackConfig = field(default_factory=PhotonJPStackConfig)
    decoder: PhotonJPStackConfig = field(default_factory=PhotonJPStackConfig)
    rec_loss_weight: float = 1.0
    encoder_block_local: bool = False
    encoder_window: int | None = None
    decoder_lookback: int = 0
    decoder_stream: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.encoder, dict):
            known = {f.name for f in fields(PhotonJPStackConfig)}
            object.__setattr__(
                self,
                "encoder",
                PhotonJPStackConfig(
                    **{k: v for k, v in self.encoder.items() if k in known}
                ),
            )
        if isinstance(self.decoder, dict):
            known = {f.name for f in fields(PhotonJPStackConfig)}
            object.__setattr__(
                self,
                "decoder",
                PhotonJPStackConfig(
                    **{k: v for k, v in self.decoder.items() if k in known}
                ),
            )


@dataclass(frozen=True)
class PhotonJPConfig:
    """Top-level PHOTON-JP model configuration matching model_config.json."""

    vocab_size: int = 99584
    d_token: int = 512
    max_seq_len: int = 1024
    levels: tuple[PhotonJPLevelConfig, ...] = field(default_factory=tuple)
    tie_word_embeddings: bool = True
    scale_embeddings: bool = True
    init_std: float = 0.02
    rec_loss_alpha: float = 0.3
    rec_loss_kind: str = "cosine"
    rec_loss_detach_target: bool = True
    rec_loss_min_level: int = 2
    chunk_cond_prob: float = 0.0
    recursive_decoder_input: bool = False
    global_skip: bool = False
    tie_mid_levels: bool = False
    z_loss_weight: float = 1e-4
    logit_softcap: float | None = None
    mtp_depth: int = 1
    mtp_loss_weight: float = 0.1
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        lvs = tuple(
            PhotonJPLevelConfig(
                **{k: v for k, v in lv.items() if k in {f.name for f in fields(PhotonJPLevelConfig)}}
            )
            if isinstance(lv, dict)
            else lv
            for lv in self.levels
        )
        object.__setattr__(self, "levels", lvs)
        if not self.levels:
            raise ValueError("PhotonJPConfig.levels must not be empty")

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    @property
    def chunk_product(self) -> int:
        p = 1
        for lv in self.levels:
            p *= lv.chunk_size
        return p

    def cumulative_chunk(self, level: int) -> int:
        """Cumulative chunk product C_<=level for 1-indexed level."""
        p = 1
        for lv in self.levels[:level]:
            p *= lv.chunk_size
        return p

    def width(self, level: int) -> int:
        """Hidden dimension at 0-indexed token level (0) or 1-indexed level."""
        if level == 0:
            return self.d_token
        return self.levels[level - 1].encoder.d_model

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PhotonJPConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> "PhotonJPConfig":
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        if "model" in data and isinstance(data["model"], dict):
            data = data["model"]
        return cls.from_dict(data)
