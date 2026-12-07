"""Strict safetensors importer and weight mapper for ChiTako PHOTON-JP checkpoints."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from .config import PhotonJPConfig, PhotonJPLevelConfig, PhotonJPStackConfig
from .mla import GQAAttentionParams, MLAAttentionParams
from .model import (
    BlockParams,
    ChunkerParams,
    ConverterParams,
    LevelParams,
    PhotonJPParams,
    StackParams,
)
from .moe import GroupedExpertsParams, MoEParams, RouterParams, SwiGLUParams

PINNED_250M_REPO = "ChiTako/unofficial-photon-repro-ja-250m-v4-2b"
PINNED_250M_REV = "f522988ff2f4db51a7bb04ab3c593f1d4c4f7bac"
PINNED_250M_SAFETENSORS_SHA256 = (
    "760cc776d63dd6f4c0c348ee0837feca26155684298fa3d2e608bbf39f7536b6"
)


@dataclass
class ImportReport:
    source: str
    revision: str | None
    safetensors_sha256: str | None
    total_checkpoint_tensors: int
    consumed_tensors: int
    unused_training_tensors: tuple[str, ...]
    total_params: int


@dataclass
class LoadedPhotonJP:
    config: PhotonJPConfig
    params: PhotonJPParams
    tokenizer: Any
    report: ImportReport


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class _TensorReader:
    """Explicit key tracker ensuring every checkpoint tensor is accounted for."""

    def __init__(self, raw: dict[str, jax.Array], dtype: jnp.dtype):
        self.raw = raw
        self.dtype = dtype
        self.consumed: set[str] = set()

    def take(
        self,
        key: str,
        expected_shape: tuple[int, ...] | None = None,
        *,
        transpose: bool = False,
        permute: tuple[int, ...] | None = None,
        cast: bool = True,
    ) -> jax.Array:
        if key not in self.raw:
            raise ValueError(f"Missing required checkpoint tensor: {key!r}")
        arr = self.raw[key]
        if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
            raise ValueError(
                f"Shape mismatch for {key!r}: expected {expected_shape}, got {tuple(arr.shape)}"
            )
        if transpose:
            if arr.ndim != 2:
                raise ValueError(f"Cannot 2D-transpose {key!r} with shape {arr.shape}")
            arr = arr.T
        elif permute is not None:
            arr = jnp.transpose(arr, permute)
        if cast:
            arr = arr.astype(self.dtype)
        self.consumed.add(key)
        return arr

    def has(self, key: str) -> bool:
        return key in self.raw


def _load_swiglu(
    reader: _TensorReader, prefix: str, d_model: int, inter: int
) -> SwiGLUParams:
    return SwiGLUParams(
        w_gate=reader.take(f"{prefix}.w_gate.weight", (inter, d_model), transpose=True),
        w_up=reader.take(f"{prefix}.w_up.weight", (inter, d_model), transpose=True),
        w_down=reader.take(f"{prefix}.w_down.weight", (d_model, inter), transpose=True),
    )


def _load_gqa(
    reader: _TensorReader, prefix: str, stack_cfg: PhotonJPStackConfig
) -> GQAAttentionParams:
    att = stack_cfg.attention
    d = stack_cfg.d_model
    hd = att.resolve_head_dim(d)
    qnorm = reader.take(f"{prefix}.qnorm.weight", (hd,)) if att.qk_norm else None
    knorm = reader.take(f"{prefix}.knorm.weight", (hd,)) if att.qk_norm else None
    w_gate = (
        reader.take(f"{prefix}.w_gate.weight", (att.n_heads, d), transpose=True)
        if att.output_gate
        else None
    )
    return GQAAttentionParams(
        wq=reader.take(f"{prefix}.wq.weight", (att.n_heads * hd, d), transpose=True),
        wk=reader.take(f"{prefix}.wk.weight", (att.n_kv_heads * hd, d), transpose=True),
        wv=reader.take(f"{prefix}.wv.weight", (att.n_kv_heads * hd, d), transpose=True),
        wo=reader.take(f"{prefix}.wo.weight", (d, att.n_heads * hd), transpose=True),
        qnorm=qnorm,
        knorm=knorm,
        w_gate=w_gate,
    )


def _load_mla(
    reader: _TensorReader, prefix: str, stack_cfg: PhotonJPStackConfig
) -> MLAAttentionParams:
    att = stack_cfg.attention
    d = stack_cfg.d_model
    h = att.n_heads
    kv_lora = att.mla_kv_lora_rank
    qk_nope = att.mla_qk_nope_head_dim
    qk_rope = att.mla_qk_rope_head_dim
    v_dim = att.mla_v_head_dim
    hd = qk_nope + qk_rope

    if att.mla_q_lora_rank:
        wq_a = reader.take(f"{prefix}.wq_a.weight", (att.mla_q_lora_rank, d), transpose=True)
        q_norm = reader.take(f"{prefix}.q_norm.weight", (att.mla_q_lora_rank,))
        wq_b = reader.take(
            f"{prefix}.wq_b.weight", (h * hd, att.mla_q_lora_rank), transpose=True
        )
        wq = None
    else:
        wq_a = q_norm = wq_b = None
        wq = reader.take(f"{prefix}.wq.weight", (h * hd, d), transpose=True)

    wkv_a = reader.take(f"{prefix}.wkv_a.weight", (kv_lora + qk_rope, d), transpose=True)
    kv_norm = reader.take(f"{prefix}.kv_norm.weight", (kv_lora,))
    wkv_b_raw = reader.take(
        f"{prefix}.wkv_b.weight", (h * (qk_nope + v_dim), kv_lora), transpose=False
    )
    wo_raw = reader.take(f"{prefix}.wo.weight", (d, h * v_dim), transpose=False)

    # Fold W^{UK} and (W^{UV} @ W^O) for absorbed latent cache execution.
    wkv_b_views = wkv_b_raw.reshape((h, qk_nope + v_dim, kv_lora))
    w_uk = wkv_b_views[:, :qk_nope, :]
    w_uv = wkv_b_views[:, qk_nope:, :]
    wo_t = wo_raw.T
    wo_views = wo_t.reshape((h, v_dim, d))
    wo_absorbed = jnp.einsum(
        "hvl,hvd->hld", w_uv.astype(jnp.float32), wo_views.astype(jnp.float32)
    ).astype(wo_t.dtype)

    qnorm = reader.take(f"{prefix}.qnorm.weight", (hd,)) if att.qk_norm else None
    knorm = reader.take(f"{prefix}.knorm.weight", (hd,)) if att.qk_norm else None
    w_gate = (
        reader.take(f"{prefix}.w_gate.weight", (h, d), transpose=True)
        if att.output_gate
        else None
    )

    return MLAAttentionParams(
        wkv_a=wkv_a,
        kv_norm=kv_norm,
        wkv_b=wkv_b_raw.T,
        wo=wo_t,
        w_uk=w_uk,
        wo_absorbed=wo_absorbed,
        wq_a=wq_a,
        q_norm=q_norm,
        wq_b=wq_b,
        wq=wq,
        qnorm=qnorm,
        knorm=knorm,
        w_gate=w_gate,
    )


def _load_stack(
    reader: _TensorReader, prefix: str, stack_cfg: PhotonJPStackConfig
) -> StackParams:
    layers: list[BlockParams] = []
    d = stack_cfg.d_model
    for idx in range(stack_cfg.n_layers):
        lp = f"{prefix}.layers.{idx}"
        attn_norm = reader.take(f"{lp}.attn_norm.weight", (d,))
        attn = (
            _load_mla(reader, f"{lp}.attn", stack_cfg)
            if stack_cfg.attention.kind == "mla"
            else _load_gqa(reader, f"{lp}.attn", stack_cfg)
        )
        ffn_norm = reader.take(f"{lp}.ffn_norm.weight", (d,))
        use_moe = stack_cfg.moe.enabled and idx >= stack_cfg.n_dense_layers
        if use_moe:
            m = stack_cfg.moe
            router = RouterParams(
                weight=reader.take(
                    f"{lp}.ffn.router.weight", (m.n_routed_experts, d), transpose=True
                ),
                expert_bias=reader.take(
                    f"{lp}.ffn.router.expert_bias", (m.n_routed_experts,)
                ),
            )
            experts = GroupedExpertsParams(
                w_gate_up=reader.take(
                    f"{lp}.ffn.experts.w_gate_up",
                    (m.n_routed_experts, d, 2 * m.expert_inter_size),
                ),
                w_down=reader.take(
                    f"{lp}.ffn.experts.w_down",
                    (m.n_routed_experts, m.expert_inter_size, d),
                ),
            )
            shared = (
                _load_swiglu(
                    reader,
                    f"{lp}.ffn.shared",
                    d,
                    (m.shared_inter_size or m.expert_inter_size) * m.n_shared_experts,
                )
                if m.n_shared_experts > 0
                else None
            )
            ffn: SwiGLUParams | MoEParams = MoEParams(router=router, experts=experts, shared=shared)
        else:
            ffn = _load_swiglu(reader, f"{lp}.ffn", d, stack_cfg.ffn_inter_size)

        if stack_cfg.learned_residual_scale:
            res_attn = reader.take(f"{lp}.res_attn", (d,))
            out_attn = reader.take(f"{lp}.out_attn", (d,))
            res_ffn = reader.take(f"{lp}.res_ffn", (d,))
            out_ffn = reader.take(f"{lp}.out_ffn", (d,))
        else:
            res_attn = out_attn = res_ffn = out_ffn = None

        layers.append(
            BlockParams(
                attn_norm=attn_norm,
                attn=attn,
                ffn_norm=ffn_norm,
                ffn=ffn,
                res_attn=res_attn,
                out_attn=out_attn,
                res_ffn=res_ffn,
                out_ffn=out_ffn,
            )
        )
    norm = reader.take(f"{prefix}.norm.weight", (d,))
    return StackParams(layers=tuple(layers), norm=norm)


def _is_expected_unused_training_key(key: str, n_levels: int) -> bool:
    if key.startswith("mtp."):
        return True
    if key == "levels.0.start_latent" and n_levels > 1:
        # Only top level right-shifts and reads start_latent during inference.
        return True
    for suffix in (
        ".router.pid_integral",
        ".router.pid_prev_err",
        ".router.load_counter",
        ".inv_freq",
        ".cos_cached",
        ".sin_cached",
    ):
        if key.endswith(suffix):
            return True
    return False


def photon_jp_params_from_tensors(
    raw_tensors: dict[str, jax.Array],
    cfg: PhotonJPConfig,
    *,
    dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[PhotonJPParams, list[str]]:
    """Map safetensors arrays into ``PhotonJPParams`` with strict key accounting."""
    reader = _TensorReader(raw_tensors, dtype=dtype)
    embed = reader.take("embed.weight", (cfg.vocab_size, cfg.d_token))
    final_norm = reader.take("final_norm.weight", (cfg.d_token,))
    lm_head = (
        None
        if cfg.tie_word_embeddings
        else reader.take("lm_head.weight", (cfg.vocab_size, cfg.d_token), transpose=True)
    )

    levels: list[LevelParams] = []
    d_below = cfg.d_token
    for i, lv_cfg in enumerate(cfg.levels):
        lp = f"levels.{i}"
        d_here = lv_cfg.encoder.d_model
        chunk = lv_cfg.chunk_size
        r = lv_cfg.converter_width
        k_eff = min(lv_cfg.converter_kernel, r) if r > 1 else 1

        # Chunker
        c_norm = reader.take(f"{lp}.chunker.norm.weight", (d_below,))
        c_out_norm = reader.take(f"{lp}.chunker.out_norm.weight", (d_here,))
        if lv_cfg.chunker == "concat":
            chunker = ChunkerParams(
                norm=c_norm,
                out_norm=c_out_norm,
                proj=reader.take(
                    f"{lp}.chunker.proj.weight", (d_here, chunk * d_below), transpose=True
                ),
            )
        elif lv_cfg.chunker == "conv":
            chunker = ChunkerParams(
                norm=c_norm,
                out_norm=c_out_norm,
                conv_w=reader.take(
                    f"{lp}.chunker.conv.weight",
                    (d_here, d_below, chunk),
                    permute=(2, 1, 0),
                ),
                proj=reader.take(
                    f"{lp}.chunker.proj.weight", (d_here, d_here), transpose=True
                ),
            )
        else:  # attnpool
            chunker = ChunkerParams(
                norm=c_norm,
                out_norm=c_out_norm,
                query=reader.take(f"{lp}.chunker.query", (1, 1, d_below)),
                kv=reader.take(
                    f"{lp}.chunker.kv.weight", (2 * d_below, d_below), transpose=True
                ),
                proj=reader.take(
                    f"{lp}.chunker.proj.weight", (d_here, d_below), transpose=True
                ),
            )

        encoder = _load_stack(reader, f"{lp}.encoder", lv_cfg.encoder)

        # Converter
        d_skip = cfg.levels[-1].encoder.d_model if (cfg.global_skip and i + 1 < cfg.n_levels) else 0
        skip_norm = (
            reader.take(f"{lp}.converter.skip_norm.weight", (d_skip,)) if d_skip else None
        )
        converter = ConverterParams(
            norm=reader.take(f"{lp}.converter.norm.weight", (d_here,)),
            fanout=reader.take(
                f"{lp}.converter.fanout.weight",
                (r * d_below, d_here + d_skip),
                transpose=True,
            ),
            conv_w=reader.take(
                f"{lp}.converter.conv.weight",
                (d_below, 1, k_eff),
                permute=(2, 1, 0),
            ),
            out_norm=reader.take(f"{lp}.converter.out_norm.weight", (d_below,)),
            skip_norm=skip_norm,
        )

        decoder = _load_stack(reader, f"{lp}.decoder", lv_cfg.decoder)
        if i == cfg.n_levels - 1 or not reader.has(f"{lp}.start_latent"):
            start_latent = (
                reader.take(f"{lp}.start_latent", (d_here,))
                if reader.has(f"{lp}.start_latent")
                else jnp.zeros((d_here,), dtype=dtype)
            )
        else:
            # Non-top start_latent is present in safetensors but unused in inference.
            start_latent = jnp.zeros((d_here,), dtype=dtype)

        levels.append(
            LevelParams(
                chunker=chunker,
                encoder=encoder,
                converter=converter,
                decoder=decoder,
                start_latent=start_latent,
            )
        )
        d_below = d_here

    remaining = sorted(set(raw_tensors.keys()) - reader.consumed)
    unused_training: list[str] = []
    unexpected: list[str] = []
    for k in remaining:
        if _is_expected_unused_training_key(k, cfg.n_levels):
            unused_training.append(k)
        else:
            unexpected.append(k)
    if unexpected:
        raise ValueError(
            f"Unexpected unmapped checkpoint tensors ({len(unexpected)}): {unexpected[:10]}"
        )

    params = PhotonJPParams(
        embed=embed,
        levels=tuple(levels),
        final_norm=final_norm,
        lm_head=lm_head,
    )
    return params, unused_training


def load_photon_jp_checkpoint(
    source: str | Path = PINNED_250M_REPO,
    *,
    revision: str | None = None,
    dtype: jnp.dtype = jnp.bfloat16,
    verify_sha256: bool = True,
    local_files_only: bool = False,
) -> LoadedPhotonJP:
    """Load PHOTON-JP config, safetensors weights, and tokenizer directly into JAX."""
    from safetensors.flax import load_file
    from tokenizers import Tokenizer

    src_path = Path(source)
    if src_path.exists():
        cfg_path = src_path / "model_config.json"
        st_path = src_path / "model.safetensors"
        tok_path = src_path / "tokenizer.json"
        rev_used = revision
    else:
        from huggingface_hub import hf_hub_download

        rev_used = revision or (PINNED_250M_REV if source == PINNED_250M_REPO else None)
        cfg_path = Path(
            hf_hub_download(
                str(source),
                "model_config.json",
                revision=rev_used,
                local_files_only=local_files_only,
            )
        )
        st_path = Path(
            hf_hub_download(
                str(source),
                "model.safetensors",
                revision=rev_used,
                local_files_only=local_files_only,
            )
        )
        tok_path = Path(
            hf_hub_download(
                str(source),
                "tokenizer.json",
                revision=rev_used,
                local_files_only=local_files_only,
            )
        )

    sha: str | None = None
    if verify_sha256:
        sha = _sha256_file(st_path)
        if str(source) == PINNED_250M_REPO and rev_used == PINNED_250M_REV:
            if sha != PINNED_250M_SAFETENSORS_SHA256:
                raise ValueError(
                    f"SHA-256 mismatch for {st_path}: {sha} != {PINNED_250M_SAFETENSORS_SHA256}"
                )

    cfg = PhotonJPConfig.load(cfg_path)
    raw = load_file(str(st_path))
    params, unused_training = photon_jp_params_from_tensors(raw, cfg, dtype=dtype)
    tokenizer = Tokenizer.from_file(str(tok_path))

    # Count original checkpoint tensors consumed cleanly
    consumed_count = len(raw) - len(unused_training)
    total_params = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    report = ImportReport(
        source=str(source),
        revision=rev_used,
        safetensors_sha256=sha,
        total_checkpoint_tensors=len(raw),
        consumed_tensors=consumed_count,
        unused_training_tensors=tuple(unused_training),
        total_params=total_params,
    )
    return LoadedPhotonJP(config=cfg, params=params, tokenizer=tokenizer, report=report)
