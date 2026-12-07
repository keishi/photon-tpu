"""Operation-level and end-to-end hardware roofline profiler for RTX 5080 / GPU / TPU."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    count_params,
    init_photon_params,
    init_vanilla_params,
    photon_forward,
    vanilla_forward,
)
from photon_tpu.model import (
    apply_chunker,
    apply_lm_head,
    converter_forward,
    cosine_distance,
    dec_token_states,
    embed_tokens,
    encoder_level_forward,
    local_decoder_forward,
    local_decoder_predict_next,
)
from photon_tpu.nn import apply_mlp, causal_block, init_block, linear
from training.data import TokenDataset
from training.optim import adamw_update, cosine_warmup_lr, init_adamw
from training.train import build_model_config, cross_entropy_loss, estimate_train_flops_per_token

RTX5080_PEAK_TFLOPS = 112.6
RTX5080_PEAK_GB_S = 960.0


def _cast_bf16(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), tree)


def _sync_time(
    fn: Callable[[], Any], warmup: int = 5, iters: int = 30
) -> dict[str, float]:
    """Synchronized median/mean wall time in ms for a single callable."""
    for _ in range(warmup):
        out = fn()
        jax.block_until_ready(out)
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(statistics.median(times_ms)),
        "mean_ms": float(statistics.mean(times_ms)),
        "min_ms": float(min(times_ms)),
    }


def _block_flops(dim: int, num_layers: int, ffn_hidden: int, tokens: int, avg_span: float) -> float:
    gemm = 2.0 * (4.0 * dim * dim + 3.0 * dim * ffn_hidden)
    attn = 4.0 * dim * avg_span
    return float(num_layers) * float(tokens) * (gemm + attn)


def estimate_true_slot_flops_per_token(
    variant: str, cfg: PhotonConfig | VanillaConfig, seq_len: int
) -> float:
    """True training FLOPs/tok including exact local decoder slot factor (R+C-1)/C."""
    if variant == "vanilla":
        return estimate_train_flops_per_token("vanilla", cfg, seq_len)
    assert isinstance(cfg, PhotonConfig)
    # Reuse legacy estimator but fix local decoder scale_down to include prefix slots (R+C-1)/C.
    # Base estimate_train_flops_per_token assumed 1.0x instead of (R+C-1)/C on level 0..L-1.
    legacy = estimate_train_flops_per_token(variant, cfg, seq_len)
    extra = 0.0
    for l in range(cfg.num_levels):
        c = cfg.chunk_sizes[l]
        r = cfg.converter_prefix_lengths[l]
        extra_mid = cfg.l1_mid_prefix_length if (l == 0 and cfg.l1_mode == "staggered") else 0
        scale_prev = 1
        for k in range(l):
            scale_prev *= cfg.chunk_sizes[k]
        d_l = cfg.decoder_hidden_sizes[l]
        ffn_h = cfg.intermediate_size if cfg.intermediate_size is not None else int(d_l * cfg.mlp_ratio * 2 / 3)
        slots = r + extra_mid + c - 1
        span = 0.5 * (slots + 1)
        blk_1tok = 2.0 * (4.0 * d_l * d_l + 3.0 * d_l * ffn_h) + 4.0 * d_l * span
        # Legacy counted 1.0 * (slots / base_slots if staggered) per raw token in level l?
        # Compute exact slot ratio (slots / c) vs 1.0 (or 6/5 for staggered).
        old_mult = ((r + extra_mid + c - 1) / (r + c - 1)) if extra_mid else 1.0
        true_mult = slots / float(c)
        extra += (true_mult - old_mult) * cfg.decoder_layers[l] * blk_1tok / float(scale_prev)
    return legacy + 3.0 * extra


def profile_micro_ops() -> dict[str, Any]:
    """Profile isolated blocks, local decoder, FFN, chunker/converter, fwd/bwd, and AdamW."""
    out: dict[str, Any] = {}
    dtype = jnp.bfloat16
    B, S, D, H, FFN = 32, 512, 384, 6, 1024

    # 1. Coarse attention blocks (6 layers each): Vanilla S=512 (cudnn/xla), A1 S=128 (xla/cudnn), L2 S=32
    key = jax.random.PRNGKey(1)
    blks_6 = tuple(
        init_block(jax.random.PRNGKey(10 + i), D, H, 4.0, "llama", FFN, dtype=dtype)
        for i in range(6)
    )
    rope_theta = 10000.0
    for label, seq, backend in (
        ("coarse_6L_S512_cudnn", 512, "cudnn"),
        ("coarse_6L_S512_xla", 512, "xla"),
        ("coarse_6L_S128_cudnn", 128, "cudnn"),
        ("coarse_6L_S128_xla", 128, "xla"),
        ("coarse_6L_S32_xla", 32, "xla"),
    ):
        x = jax.random.normal(key, (B, seq, D), dtype=dtype)

        @jax.jit
        def _run_blk(xb):
            h = xb
            for b in blks_6:
                h = causal_block(b, h, H, rope_theta, attn_backend=backend)
            return h

        t = _sync_time(lambda: _run_blk(x))
        flops = _block_flops(D, 6, FFN, B * seq, 0.5 * seq)
        tflops = flops / (t["median_ms"] * 1e-3) / 1e12
        out[label] = {**t, "flops": flops, "tflops": tflops, "mfu_pct": 100.0 * tflops / RTX5080_PEAK_TFLOPS}

    # 2. Local chunk attention & 3D vs 2D FFN on [4096, 5, 384]
    N_chunks, L_slots = B * (S // 4), 5
    x_chunk3 = jax.random.normal(key, (N_chunks, L_slots, D), dtype=dtype)
    x_chunk2 = x_chunk3.reshape(N_chunks * L_slots, D)

    @jax.jit
    def _dec_6L(xb):
        h = xb
        for b in blks_6:
            h = causal_block(b, h, H, rope_theta, attn_backend="xla")
        return h

    t_dec = _sync_time(lambda: _dec_6L(x_chunk3))
    fl_dec = _block_flops(D, 6, FFN, N_chunks * L_slots, 3.0)
    tf_dec = fl_dec / (t_dec["median_ms"] * 1e-3) / 1e12
    out["local_dec_6L_4096x5_xla"] = {**t_dec, "flops": fl_dec, "tflops": tf_dec, "mfu_pct": 100.0 * tf_dec / RTX5080_PEAK_TFLOPS}

    # 6-layer SwiGLU FFN only: Vanilla [32,512,384] vs Dec 3D [4096,5,384] vs Dec 2D [20480,384] vs Coarse [32,128,384]
    x_van = jax.random.normal(key, (B, S, D), dtype=dtype)
    x_crs = jax.random.normal(key, (B, 128, D), dtype=dtype)
    for label, inp in (
        ("ffn_6L_vanilla_32x512", x_van),
        ("ffn_6L_dec_3d_4096x5", x_chunk3),
        ("ffn_6L_dec_2d_20480", x_chunk2),
        ("ffn_6L_coarse_32x128", x_crs),
    ):
        @jax.jit
        def _run_ffn(xb):
            h = xb
            for b in blks_6:
                h = h + apply_mlp(b.mlp, h)
            return h

        tokens_f = inp.shape[0] * (inp.shape[1] if inp.ndim == 3 else 1)
        t_f = _sync_time(lambda: _run_ffn(inp))
        fl_f = 6.0 * float(tokens_f) * 2.0 * 3.0 * D * FFN
        tf_f = fl_f / (t_f["median_ms"] * 1e-3) / 1e12
        out[label] = {**t_f, "flops": fl_f, "tflops": tf_f, "mfu_pct": 100.0 * tf_f / RTX5080_PEAK_TFLOPS}

    # Compare local chunk attention [4096, 6, 5, 64] current f32 einsum vs bf16 einsum vs xla dot_product_attention
    q3 = jax.random.normal(key, (N_chunks, H, L_slots, D // H), dtype=dtype)
    k3 = jax.random.normal(jax.random.PRNGKey(2), (N_chunks, H, L_slots, D // H), dtype=dtype)
    v3 = jax.random.normal(jax.random.PRNGKey(3), (N_chunks, H, L_slots, D // H), dtype=dtype)
    mask5 = jnp.tril(jnp.ones((L_slots, L_slots), dtype=jnp.bool_))[None, None, :, :]

    @jax.jit
    def _attn_f32_einsum(q, k, v):
        sc = jnp.einsum("bhsd,bhtd->bhst", q.astype(jnp.float32), k.astype(jnp.float32)) * (1.0 / 8.0)
        sc = jnp.where(mask5, sc, -1e30)
        w = jax.nn.softmax(sc, axis=-1).astype(dtype)
        return jnp.einsum("bhst,bhtd->bhsd", w, v)

    @jax.jit
    def _attn_bf16_einsum(q, k, v):
        sc = jnp.einsum("bhsd,bhtd->bhst", q, k, preferred_element_type=jnp.float32) * (1.0 / 8.0)
        sc = jnp.where(mask5, sc, -1e30)
        w = jax.nn.softmax(sc, axis=-1).astype(dtype)
        return jnp.einsum("bhst,bhtd->bhsd", w, v, preferred_element_type=jnp.float32).astype(dtype)

    @jax.jit
    def _attn_dpa(q, k, v):
        qt = jnp.transpose(q, (0, 2, 1, 3))
        kt = jnp.transpose(k, (0, 2, 1, 3))
        vt = jnp.transpose(v, (0, 2, 1, 3))
        o = jax.nn.dot_product_attention(qt, kt, vt, scale=1.0 / 8.0, is_causal=True, implementation="xla")
        return jnp.transpose(o, (0, 2, 1, 3))

    for label, fn in (
        ("local_attn_1L_f32_einsum", _attn_f32_einsum),
        ("local_attn_1L_bf16_einsum", _attn_bf16_einsum),
        ("local_attn_1L_dpa_xla", _attn_dpa),
    ):
        out[label] = _sync_time(lambda f=fn: f(q3, k3, v3), warmup=5, iters=50)

    del blks_6, x_van, x_crs, x_chunk3, x_chunk2, q3, k3, v3
    jax.clear_caches()
    gc.collect()

    # 3. Chunker, Converter, Auxiliary overhead (next_state + cosine rec_loss), Forward vs Value&Grad, AdamW
    cfg_a1 = build_model_config("photon_a", "nano_a1", vocab_size=4096)
    cfg_van = build_model_config("vanilla", "nano30m", vocab_size=4096)
    cfg_l2 = build_model_config("photon_a", "nano30m", vocab_size=4096, converter_alignment="predictive_parent")

    ids = jax.random.randint(key, (B, S), 0, 4096, dtype=jnp.int32)
    y_ids = jax.random.randint(jax.random.PRNGKey(4), (B, S), 0, 4096, dtype=jnp.int32)

    p_a1_fp32 = init_photon_params(key, cfg_a1, dtype=jnp.float32)
    p_a1_bf16 = _cast_bf16(p_a1_fp32)
    opt_a1 = init_adamw(p_a1_fp32)

    @jax.jit
    def _a1_aux_overhead(p, xb):
        x0 = embed_tokens(p, xb)
        parent = encoder_level_forward(p.encoder_levels[0], cfg_a1, 0, x0, attn_backend="auto")
        pref = converter_forward(p.converters[0], parent, 2, 384, num_chunks=128)
        dec0 = dec_token_states(p, xb, x0)
        recon = local_decoder_forward(p.decoders[0], dec0, pref, 4, 2, 6, 10000.0, attn_backend="auto")
        rec = jnp.mean(cosine_distance(recon, dec0))
        ns = local_decoder_predict_next(p.decoders[0], pref[:, :0, :, :] if False else converter_forward(p.converters[0], parent, 2, 384, num_chunks=1), dec0[:, S:, :], 2, 6, 10000.0)
        return rec, ns

    out["a1_forward_plus_aux_ms"] = _sync_time(lambda: _a1_aux_overhead(p_a1_bf16, ids))

    @jax.jit
    def _a1_fwd_only(p, xb):
        return photon_forward(p, cfg_a1, xb, attn_backend="auto").logits

    @jax.jit
    def _a1_fwd_bwd(p32, xb, yb):
        def _loss(pf):
            pb = _cast_bf16(pf)
            lg = photon_forward(pb, cfg_a1, xb, attn_backend="auto").logits
            return cross_entropy_loss(lg, yb)
        return jax.value_and_grad(_loss)(p32)

    @jax.jit
    def _a1_adamw(p32, g32, st):
        return adamw_update(p32, g32, st, lr=jnp.asarray(3e-4, dtype=jnp.float32))

    _, grads_a1 = _a1_fwd_bwd(p_a1_fp32, ids, y_ids)
    jax.block_until_ready(grads_a1)
    out["a1_fwd_ms"] = _sync_time(lambda: _a1_fwd_only(p_a1_bf16, ids))
    out["a1_fwd_bwd_ms"] = _sync_time(lambda: _a1_fwd_bwd(p_a1_fp32, ids, y_ids))
    t_adamw = _sync_time(lambda: _a1_adamw(p_a1_fp32, grads_a1, opt_a1))
    n_p_a1 = count_params(p_a1_fp32)["total"]
    # AdamW traffic: read p,g,m,v (16B) + write p,m,v (12B) + grad_norm read (4B) ~ 32 B/param
    adamw_bw = (n_p_a1 * 32.0) / (t_adamw["median_ms"] * 1e-3) / 1e9
    out["a1_adamw"] = {**t_adamw, "params": n_p_a1, "est_gb_s": adamw_bw, "bw_util_pct": 100.0 * adamw_bw / RTX5080_PEAK_GB_S}

    del p_a1_fp32, p_a1_bf16, opt_a1, grads_a1
    jax.clear_caches()
    gc.collect()

    # Vanilla Fwd / Fwd+Bwd / AdamW comparison
    p_van_fp32 = init_vanilla_params(key, cfg_van, dtype=jnp.float32)
    p_van_bf16 = _cast_bf16(p_van_fp32)
    opt_van = init_adamw(p_van_fp32)

    @jax.jit
    def _van_fwd_only(p, xb):
        return vanilla_forward(p, cfg_van, xb, attn_backend="auto")

    @jax.jit
    def _van_fwd_bwd(p32, xb, yb):
        def _loss(pf):
            pb = _cast_bf16(pf)
            lg = vanilla_forward(pb, cfg_van, xb, attn_backend="auto")
            return cross_entropy_loss(lg, yb)
        return jax.value_and_grad(_loss)(p32)

    @jax.jit
    def _van_adamw(p32, g32, st):
        return adamw_update(p32, g32, st, lr=jnp.asarray(3e-4, dtype=jnp.float32))

    _, grads_van = _van_fwd_bwd(p_van_fp32, ids, y_ids)
    jax.block_until_ready(grads_van)
    out["vanilla_fwd_ms"] = _sync_time(lambda: _van_fwd_only(p_van_bf16, ids))
    out["vanilla_fwd_bwd_ms"] = _sync_time(lambda: _van_fwd_bwd(p_van_fp32, ids, y_ids))
    t_adamw_v = _sync_time(lambda: _van_adamw(p_van_fp32, grads_van, opt_van))
    n_p_van = count_params(p_van_fp32)["total"]
    out["vanilla_adamw"] = {
        **t_adamw_v,
        "params": n_p_van,
        "est_gb_s": (n_p_van * 32.0) / (t_adamw_v["median_ms"] * 1e-3) / 1e9,
    }

    del p_van_fp32, p_van_bf16, opt_van, grads_van
    jax.clear_caches()
    gc.collect()
    return out


def profile_data_and_host_sync() -> dict[str, Any]:
    """Compare BPE vs UTF-8 host get_batch latency + per-step sync vs async GPU pipeline."""
    out: dict[str, Any] = {}
    for label, path in (
        ("ja_bpe4k", Path("data/aozora_ja/bpe4k/train.bin")),
        ("ja_utf8", Path("data/aozora_ja/utf8/train.bin")),
        ("en_ts4k", Path("data/tinystories_4k/train.bin")),
    ):
        if not path.exists():
            continue
        ds = TokenDataset(path, seq_len=512, seed=1337)
        # Warm 5 batches
        for s in range(5):
            _ = ds.get_batch(s, 32)
        t_fancy = []
        for s in range(5, 55):
            t0 = time.perf_counter()
            xb, yb = ds.get_batch(s, 32)
            t_fancy.append((time.perf_counter() - t0) * 1000.0)

        # Slice-based alternative (32 slices of len 513 instead of 32*513 gather indices)
        t_slice = []
        for s in range(55, 105):
            t0 = time.perf_counter()
            idx = (np.arange(32, dtype=np.int64) + s * 32) % ds.num_sequences
            starts = ds.perm_offsets[idx]
            seqs = np.stack([ds.data[int(st) : int(st) + 513] for st in starts]).astype(np.int32)
            _ = (seqs[:, :-1], seqs[:, 1:])
            t_slice.append((time.perf_counter() - t0) * 1000.0)

        out[label] = {
            "num_sequences": ds.num_sequences,
            "file_mb": float(path.stat().st_size / (1024**2)),
            "get_batch_fancy_median_ms": float(statistics.median(t_fancy)),
            "get_batch_slice_median_ms": float(statistics.median(t_slice)),
        }

    # Measure host-sync idle gap in real train.py loop vs async queued GPU loop on A1 & L2
    for label, scale, align, v_size in (
        ("a1_bpe4k", "nano_a1", "previous_parent", 4096),
        ("l2_utf8", "nano30m", "predictive_parent", 264),
    ):
        cfg = build_model_config("photon_a", scale, vocab_size=v_size, converter_alignment=align)
        p32 = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=jnp.float32)
        ost = init_adamw(p32)
        xb = jax.random.randint(jax.random.PRNGKey(1), (32, 512), 0, v_size, dtype=jnp.int32)
        yb = jax.random.randint(jax.random.PRNGKey(2), (32, 512), 0, v_size, dtype=jnp.int32)

        def _loss(pf, x, y):
            lg = photon_forward(_cast_bf16(pf), cfg, x, attn_backend="auto").logits
            return cross_entropy_loss(lg, y)

        gfn = jax.value_and_grad(_loss)

        @jax.jit
        def _step(pf, st, x, y, lr):
            l, g = gfn(pf, x, y)
            np_, nst, _ = adamw_update(pf, g, st, lr=lr, weight_decay=0.1, max_grad_norm=1.0)
            return np_, nst, l

        # Warmup
        for _ in range(3):
            p32, ost, l = _step(p32, ost, xb, yb, jnp.asarray(3e-4, dtype=jnp.float32))
            jax.block_until_ready(l)

        # Sync-every-step + host numpy overhead (matching current train.py)
        ds_dummy = np.random.randint(0, v_size, size=(32, 512), dtype=np.int32)
        t0 = time.perf_counter()
        rng_k = jax.random.PRNGKey(99)
        for s in range(25):
            rng_k, _ = jax.random.split(rng_k)
            slr = cosine_warmup_lr(s, max_lr=6e-4, min_lr=6e-5, warmup_steps=200, total_steps=5000)
            p32, ost, l = _step(p32, ost, jnp.asarray(ds_dummy), jnp.asarray(ds_dummy), slr)
            jax.block_until_ready(l)
        sync_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

        # Async 25-step burst (sync only at end)
        lr_const = jnp.asarray(3e-4, dtype=jnp.float32)
        t1 = time.perf_counter()
        for _ in range(25):
            p32, ost, l = _step(p32, ost, xb, yb, lr_const)
        jax.block_until_ready(l)
        async_ms = (time.perf_counter() - t1) * 1000.0 / 25.0

        out[f"pipeline_{label}"] = {
            "sync_every_step_ms": float(sync_ms),
            "async_burst_ms": float(async_ms),
            "host_sync_overhead_pct": float(100.0 * (sync_ms - async_ms) / max(sync_ms, 1e-9)),
        }
        del p32, ost, _step
        jax.clear_caches()
        gc.collect()

    return out


def profile_training_sweep(export_xprof: bool = True) -> list[dict[str, Any]]:
    """Measure pure async device training step MFU across model sizes, B, S, and vocab."""
    sweep_specs: list[tuple[str, str, PhotonConfig | VanillaConfig, int, int]] = []

    def _p135_van(vs: int) -> VanillaConfig:
        return VanillaConfig(
            vocab_size=vs,
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            intermediate_size=2048,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )

    def _p135_a1(vs: int) -> PhotonConfig:
        return PhotonConfig(
            vocab_size=vs,
            num_levels=1,
            chunk_sizes=(4,),
            encoder_hidden_sizes=(192, 768),
            decoder_hidden_sizes=(768, 768),
            encoder_layers=(6,),
            decoder_layers=(6,),
            chunker_types=("pure_concat",),
            converter_prefix_lengths=(2,),
            num_heads=12,
            intermediate_size=2048,
            tie_word_embeddings=False,
            max_position_embeddings=2048,
        )

    # Model x B sweep at S=512, vocab=4096
    for B in (16, 32, 64):
        sweep_specs.extend([
            (f"vanilla_26m_B{B}_S512_V4096", "vanilla", build_model_config("vanilla", "nano30m", vocab_size=4096), B, 512),
            (f"photon_a1_25m_B{B}_S512_V4096", "photon_a", build_model_config("photon_a", "nano_a1", vocab_size=4096), B, 512),
            (f"photon_l2_26m_B{B}_S512_V4096", "photon_a", build_model_config("photon_a", "nano30m", vocab_size=4096, converter_alignment="predictive_parent"), B, 512),
            (f"photon_stag_iso_B{B}_S512_V4096", "photon_a", build_model_config("photon_a", "nano_a1_staggered_iso", vocab_size=4096), B, 512),
        ])
    # Larger sizes at B=16, B=32 (S=512)
    for B in (16, 32):
        sweep_specs.extend([
            (f"large_a1_72m_B{B}_S512_V4096", "photon_a", build_model_config("photon_a", "nano_a1_large", vocab_size=4096), B, 512),
            (f"vanilla_135m_B{B}_S512_V4096", "vanilla", _p135_van(4096), B, 512),
            (f"photon_a1_135m_B{B}_S512_V4096", "photon_a", _p135_a1(4096), B, 512),
        ])
    # Seq length sweep at B=16
    for S in (1024, 2048):
        sweep_specs.extend([
            (f"vanilla_26m_B16_S{S}_V4096", "vanilla", build_model_config("vanilla", "nano30m", vocab_size=4096), 16, S),
            (f"photon_a1_25m_B16_S{S}_V4096", "photon_a", build_model_config("photon_a", "nano_a1", vocab_size=4096), 16, S),
            (f"photon_l2_26m_B16_S{S}_V4096", "photon_a", build_model_config("photon_a", "nano30m", vocab_size=4096, converter_alignment="predictive_parent"), 16, S),
        ])
    # Vocab alignment check on UTF-8 (V=264 unaligned vs V=256 / V=320 aligned)
    for V in (264, 256, 320):
        sweep_specs.extend([
            (f"photon_a1_B32_S512_V{V}", "photon_a", build_model_config("photon_a", "nano_a1", vocab_size=V), 32, 512),
            (f"photon_l2_B32_S512_V{V}", "photon_a", build_model_config("photon_a", "nano30m", vocab_size=V, converter_alignment="predictive_parent"), 32, 512),
        ])

    rows: list[dict[str, Any]] = []
    trace_root = Path("checkpoints/m1_rtx5080/xprof_traces")

    for label, variant, cfg, B, S in sweep_specs:
        p32 = ost = _step = xb = yb = None
        try:
            if variant == "vanilla":
                assert isinstance(cfg, VanillaConfig)
                p32 = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=jnp.float32)
            else:
                assert isinstance(cfg, PhotonConfig)
                p32 = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=jnp.float32)
            n_params = count_params(p32)["total"]
            ost = init_adamw(p32)
            xb = jax.random.randint(jax.random.PRNGKey(1), (B, S), 0, cfg.vocab_size, dtype=jnp.int32)
            yb = jax.random.randint(jax.random.PRNGKey(2), (B, S), 0, cfg.vocab_size, dtype=jnp.int32)

            def _loss(pf, x, y):
                pb = _cast_bf16(pf)
                lg = vanilla_forward(pb, cfg, x, attn_backend="auto") if variant == "vanilla" else photon_forward(pb, cfg, x, attn_backend="auto").logits
                return cross_entropy_loss(lg, y)

            gfn = jax.value_and_grad(_loss)

            @jax.jit
            def _step(pf, st, x, y, lr):
                l, g = gfn(pf, x, y)
                np_, nst, _ = adamw_update(pf, g, st, lr=lr, weight_decay=0.1, max_grad_norm=1.0)
                return np_, nst, l

            lr_c = jnp.asarray(3e-4, dtype=jnp.float32)
            for _ in range(4):
                p32, ost, l = _step(p32, ost, xb, yb, lr_c)
                jax.block_until_ready(l)

            n_iters = 20
            t0 = time.perf_counter()
            for _ in range(n_iters):
                p32, ost, l = _step(p32, ost, xb, yb, lr_c)
            jax.block_until_ready(l)
            dt_s = (time.perf_counter() - t0) / n_iters

            if export_xprof and label in ("vanilla_26m_B32_S512_V4096", "photon_a1_25m_B32_S512_V4096"):
                try:
                    tdir = trace_root / label
                    tdir.mkdir(parents=True, exist_ok=True)
                    jax.profiler.start_trace(str(tdir))
                    for _ in range(4):
                        p32, ost, l = _step(p32, ost, xb, yb, lr_c)
                    jax.block_until_ready(l)
                    jax.profiler.stop_trace()
                except Exception as exc:
                    print(f"[xprof skip] {label}: {exc}", flush=True)

            tok_s = (B * S) / dt_s
            fl_legacy = estimate_train_flops_per_token(variant, cfg, S)
            fl_true = estimate_true_slot_flops_per_token(variant, cfg, S)
            tf_legacy = tok_s * fl_legacy / 1e12
            tf_true = tok_s * fl_true / 1e12
            row = {
                "label": label,
                "variant": variant,
                "params": n_params,
                "batch_size": B,
                "seq_len": S,
                "vocab_size": cfg.vocab_size,
                "step_ms": dt_s * 1000.0,
                "tok_s": tok_s,
                "legacy_tflops": tf_legacy,
                "legacy_mfu_pct": 100.0 * tf_legacy / RTX5080_PEAK_TFLOPS,
                "true_slot_tflops": tf_true,
                "true_slot_mfu_pct": 100.0 * tf_true / RTX5080_PEAK_TFLOPS,
                "status": "ok",
            }
            print(
                f"[SWEEP] {label:32s} | {dt_s*1000:6.2f}ms | {tok_s:8,.0f} tok/s | "
                f"legacy={tf_legacy:5.1f}TF ({row['legacy_mfu_pct']:4.1f}%) | "
                f"true={tf_true:5.1f}TF ({row['true_slot_mfu_pct']:4.1f}%)",
                flush=True,
            )
            rows.append(row)
        except Exception as exc:
            print(f"[SWEEP] {label:32s} | FAILED/OOM: {exc}", flush=True)
            rows.append({"label": label, "status": "error", "error": str(exc)})
        finally:
            del p32, ost, _step, xb, yb
            jax.clear_caches()
            gc.collect()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="checkpoints/m1_rtx5080/hardware_profile_baseline.json")
    parser.add_argument("--no-xprof", action="store_true")
    args = parser.parse_args()

    print(f"Backend={jax.default_backend()}, devices={jax.devices()}", flush=True)
    micro = profile_micro_ops()
    print("\n=== MICRO-OPS ===", flush=True)
    for k, v in micro.items():
        if "tflops" in v:
            print(f"  {k:30s}: {v['median_ms']:6.3f} ms | {v['tflops']:5.1f} TFLOP/s ({v['mfu_pct']:4.1f}% peak)", flush=True)
        elif "est_gb_s" in v:
            print(f"  {k:30s}: {v['median_ms']:6.3f} ms | {v['est_gb_s']:5.1f} GB/s", flush=True)
        else:
            print(f"  {k:30s}: {v['median_ms']:6.3f} ms", flush=True)

    host = profile_data_and_host_sync()
    print("\n=== DATA & HOST SYNC ===", flush=True)
    for k, v in host.items():
        print(f"  {k:24s}: {json.dumps(v)}", flush=True)

    print("\n=== TRAINING SWEEP ===", flush=True)
    sweep = profile_training_sweep(export_xprof=not args.no_xprof)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"micro_ops": micro, "host_and_data": host, "sweep": sweep}, indent=2))
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
