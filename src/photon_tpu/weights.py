"""PyTorch verify-photon weight conversion and parameter accounting utilities."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .config import PhotonConfig, VanillaConfig
from .model import (
    ChunkerParams,
    ConverterParams,
    DecoderParams,
    EmbeddingParams,
    EncoderLevelParams,
    PhotonParams,
)
from .nn import AttentionParams, BlockParams, LinearParams, MLPParams, NormParams
from .vanilla import VanillaParams


def _arr(sd: dict[str, Any], key: str, dtype: jnp.dtype, transpose: bool = False) -> jax.Array:
    val = sd[key]
    if hasattr(val, "detach"):
        arr = val.detach().cpu().float().numpy()
    else:
        arr = np.asarray(val, dtype=np.float32)
    if transpose:
        arr = arr.T
    return jnp.asarray(arr, dtype=dtype)


def _norm_from_sd(
    sd: dict[str, Any], prefix: str, block_type: str, dtype: jnp.dtype
) -> NormParams:
    w = _arr(sd, f"{prefix}.weight", dtype)
    b = None if block_type == "llama" else _arr(sd, f"{prefix}.bias", dtype)
    return NormParams(weight=w, bias=b)


def _linear_from_sd(
    sd: dict[str, Any], prefix: str, *, bias: bool, dtype: jnp.dtype
) -> LinearParams:
    w = _arr(sd, f"{prefix}.weight", dtype, transpose=True)
    b = _arr(sd, f"{prefix}.bias", dtype) if bias else None
    return LinearParams(weight=w, bias=b)


def _block_from_sd(
    sd: dict[str, Any], prefix: str, block_type: str, dtype: jnp.dtype
) -> BlockParams:
    ln1 = _norm_from_sd(sd, f"{prefix}.ln1", block_type, dtype)
    attn = AttentionParams(
        qkv=_linear_from_sd(sd, f"{prefix}.attn.qkv", bias=False, dtype=dtype),
        out_proj=_linear_from_sd(sd, f"{prefix}.attn.out_proj", bias=False, dtype=dtype),
    )
    ln2 = _norm_from_sd(sd, f"{prefix}.ln2", block_type, dtype)
    if block_type == "llama":
        gate_w = _arr(sd, f"{prefix}.mlp.gate_proj.weight", dtype, transpose=True)
        up_w = _arr(sd, f"{prefix}.mlp.up_proj.weight", dtype, transpose=True)
        mlp = MLPParams(
            gate_up_proj=LinearParams(
                weight=jnp.concatenate([gate_w, up_w], axis=1), bias=None
            ),
            down_proj=_linear_from_sd(
                sd, f"{prefix}.mlp.down_proj", bias=False, dtype=dtype
            ),
        )
    else:
        mlp = MLPParams(
            fc1=_linear_from_sd(sd, f"{prefix}.mlp.net.0", bias=True, dtype=dtype),
            fc2=_linear_from_sd(sd, f"{prefix}.mlp.net.2", bias=True, dtype=dtype),
        )
    return BlockParams(ln1=ln1, attn=attn, ln2=ln2, mlp=mlp)


def photon_params_from_torch(
    state_dict: dict[str, Any], config: PhotonConfig, dtype: jnp.dtype = jnp.float32
) -> PhotonParams:
    """Convert a PyTorch verify-photon ``PhotonForCausalLM`` state_dict to ``PhotonParams``."""
    btype = config.block_type
    tok = _arr(state_dict, "model.embed.tok.weight", dtype)
    if btype == "llama":
        embed = EmbeddingParams(tok=tok, pos=None, norm=None)
    else:
        embed = EmbeddingParams(
            tok=tok,
            pos=_arr(state_dict, "model.embed.pos.weight", dtype),
            norm=_norm_from_sd(state_dict, "model.embed.norm", btype, dtype),
        )

    encoder_levels = []
    for l in range(config.num_levels):
        ep = f"model.encoder.levels.{l}"
        ctype = config.chunker_types[l]
        if ctype == "pure_concat":
            chunker = ChunkerParams()
        elif ctype == "paper_concat":
            chunker = ChunkerParams(
                pre_norm=_norm_from_sd(state_dict, f"{ep}.chunker.pre_norm", btype, dtype),
                proj=_linear_from_sd(state_dict, f"{ep}.chunker.proj", bias=True, dtype=dtype),
            )
        elif ctype == "concat":
            chunker = ChunkerParams(
                proj=_linear_from_sd(state_dict, f"{ep}.chunker.proj", bias=True, dtype=dtype),
                norm=_norm_from_sd(state_dict, f"{ep}.chunker.norm", btype, dtype),
            )
        elif ctype == "attn_pool":
            chunker = ChunkerParams(
                query=_arr(state_dict, f"{ep}.chunker.query", dtype),
                k_proj=_linear_from_sd(state_dict, f"{ep}.chunker.k_proj", bias=False, dtype=dtype),
                v_proj=_linear_from_sd(state_dict, f"{ep}.chunker.v_proj", bias=False, dtype=dtype),
                proj=_linear_from_sd(state_dict, f"{ep}.chunker.proj", bias=True, dtype=dtype),
                norm=_norm_from_sd(state_dict, f"{ep}.chunker.norm", btype, dtype),
            )
        else:
            chunker = ChunkerParams(
                proj=_linear_from_sd(state_dict, f"{ep}.chunker.proj", bias=True, dtype=dtype),
                norm=_norm_from_sd(state_dict, f"{ep}.chunker.norm", btype, dtype),
            )

        pos_l = None if btype == "llama" else _arr(state_dict, f"{ep}.pos.weight", dtype)
        blocks_l = tuple(
            _block_from_sd(state_dict, f"{ep}.blocks.{i}", btype, dtype)
            for i in range(config.encoder_layers[l])
        )
        final_norm_l = _norm_from_sd(state_dict, f"{ep}.final_norm", btype, dtype)
        encoder_levels.append(
            EncoderLevelParams(
                chunker=chunker, blocks=blocks_l, final_norm=final_norm_l, pos=pos_l
            )
        )

    converters = []
    decoders = []
    for l in range(config.num_levels):
        cp = f"model.converters.{l}"
        converters.append(
            ConverterParams(
                start_latent=_arr(state_dict, f"{cp}.start_latent", dtype),
                expand=_linear_from_sd(state_dict, f"{cp}.expand", bias=True, dtype=dtype),
            )
        )
        dp = f"model.decoders.{l}"
        dec_pos = None if btype == "llama" else _arr(state_dict, f"{dp}.pos", dtype)
        dec_blocks = tuple(
            _block_from_sd(state_dict, f"{dp}.blocks.{i}", btype, dtype)
            for i in range(config.decoder_layers[l])
        )
        dec_norm = _norm_from_sd(state_dict, f"{dp}.final_norm", btype, dtype)
        decoders.append(
            DecoderParams(blocks=dec_blocks, final_norm=dec_norm, pos=dec_pos)
        )

    embedder = (
        _arr(state_dict, "model.embedder.weight", dtype)
        if config.needs_decoder_embedder
        else None
    )
    lm_head = (
        None
        if config.tie_word_embeddings
        else _arr(state_dict, "lm_head.weight", dtype, transpose=True)
    )

    return PhotonParams(
        embed=embed,
        encoder_levels=tuple(encoder_levels),
        converters=tuple(converters),
        decoders=tuple(decoders),
        embedder=embedder,
        lm_head=lm_head,
    )


def vanilla_params_from_torch(
    state_dict: dict[str, Any], config: VanillaConfig, dtype: jnp.dtype = jnp.float32
) -> VanillaParams:
    """Convert a PyTorch verify-photon ``VanillaForCausalLM`` state_dict to ``VanillaParams``."""
    btype = config.block_type
    tok = _arr(state_dict, "model.tok.weight", dtype)
    pos = None if btype == "llama" else _arr(state_dict, "model.pos.weight", dtype)
    blocks = tuple(
        _block_from_sd(state_dict, f"model.blocks.{i}", btype, dtype)
        for i in range(config.num_layers)
    )
    final_norm = _norm_from_sd(state_dict, "model.final_norm", btype, dtype)
    lm_head = (
        None
        if config.tie_word_embeddings
        else _arr(state_dict, "lm_head.weight", dtype, transpose=True)
    )
    return VanillaParams(
        tok=tok, blocks=blocks, final_norm=final_norm, pos=pos, lm_head=lm_head
    )


def _subtree_size(tree: Any) -> int:
    return sum(int(x.size) for x in jax.tree_util.tree_leaves(tree))


def count_params(params: PhotonParams | VanillaParams) -> dict[str, Any]:
    """Return total unique parameters and per-component breakdown."""
    if isinstance(params, VanillaParams):
        breakdown = {
            "tok": _subtree_size(params.tok),
            "pos": _subtree_size(params.pos),
            "blocks": _subtree_size(params.blocks),
            "final_norm": _subtree_size(params.final_norm),
            "lm_head": _subtree_size(params.lm_head),
        }
        return {"total": sum(breakdown.values()), "breakdown": breakdown}

    breakdown = {
        "embed": _subtree_size(params.embed),
        "encoder_levels": [_subtree_size(lvl) for lvl in params.encoder_levels],
        "converters": [_subtree_size(conv) for conv in params.converters],
        "decoders": [_subtree_size(dec) for dec in params.decoders],
        "embedder": _subtree_size(params.embedder),
        "lm_head": _subtree_size(params.lm_head),
    }
    total = _subtree_size(params)
    return {"total": total, "breakdown": breakdown}


def count_recgen_decode_params(params: PhotonParams) -> int:
    """Count active parameters touched during RecGen decode (coarsest encoder + decoders)."""
    total = _subtree_size(params.encoder_levels[-1])
    total += _subtree_size(params.converters)
    total += _subtree_size(params.decoders)
    if params.embedder is not None:
        total += _subtree_size(params.embedder)
    else:
        total += _subtree_size(params.embed)
    total += _subtree_size(params.lm_head)
    return total
