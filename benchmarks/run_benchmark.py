"""TPU inference benchmark comparing PHOTON vs matched Vanilla Transformer.

Measures TTFT (prefill), decode throughput, total latency, active & allocated
KV-cache memory, TPU HBM stats, TPM (K tok/s/GiB), and throughput-per-dollar
across batch-size and 1K->20K context-length scaling regimes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    compute_efficiency_metrics,
    count_params,
    count_recgen_decode_params,
    detect_hardware_profile,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    make_data_parallel_mesh,
    memory_report,
    photon_decode,
    replicate_params,
    shard_batch,
    vanilla_decode_scan,
    vanilla_prefill,
)

REGIMES: dict[str, tuple[int, int]] = {
    "pf": (2048, 128),
    "de": (128, 2048),
    "de8k": (128, 8192),
    "ctx1k": (1024, 128),
    "ctx4k": (4096, 128),
    "ctx8k": (8192, 128),
    "ctx16k": (16384, 128),
    "ctx20k": (20352, 128),
    "ctx32k": (32768, 128),
    "long_de": (256, 4096),
    "quick": (32, 32),
}

DEFAULT_MODELS = ("photon_recgen_parallel", "photon_recgen_seq", "vanilla")
ALL_MODELS = (
    "photon_recgen_parallel",
    "photon_recgen_seq",
    "photon_hiergen_tf",
    "photon_hiergen",
    "vanilla",
)

GENERATION_SCHEDULES = {
    "photon_recgen_parallel": "recgen_parallel (ACL Def. B.3 + Appendix B chunk-folded)",
    "photon_recgen_seq": "recgen_sequential (ACL Def. B.3 token-sequential)",
    "photon_hiergen_tf": "hiergen_teacher_forced (training-consistent; distinct from paper Def. B.2 hiergen_paper)",
    "photon_hiergen": "hiergen_teacher_forced (training-consistent; distinct from paper Def. B.2 hiergen_paper)",
    "vanilla": "vanilla_kv_cached",
}


def build_scale_configs(scale: str) -> tuple[PhotonConfig, VanillaConfig]:
    if scale == "tiny":
        return PhotonConfig.tiny(), VanillaConfig.tiny()
    if scale == "paper600m":
        return PhotonConfig.paper_600m(), VanillaConfig.paper_600m()
    if scale == "tpu600m":
        return PhotonConfig.tpu_600m(), VanillaConfig.tpu_600m()
    if scale == "paper900m":
        return (
            PhotonConfig.paper_900m(),
            VanillaConfig(
                vocab_size=32000,
                hidden_size=1792,
                num_layers=20,
                num_heads=32,
                intermediate_size=4608,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
        )
    if scale == "paper1200m":
        return (
            PhotonConfig.paper_1200m(),
            VanillaConfig(
                vocab_size=32000,
                hidden_size=1920,
                num_layers=24,
                num_heads=32,
                intermediate_size=5120,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            ),
        )
    raise ValueError(f"unknown scale: {scale}")


def _cell_prompts(batch_size: int, prompt_len: int, vocab_size: int) -> jax.Array:
    key = jax.random.PRNGKey(1234 + 7 * batch_size + prompt_len)
    return jax.random.randint(
        key, (batch_size, prompt_len), 0, vocab_size, dtype=jnp.int32
    )


def _live_hbm_bytes() -> int | None:
    vals = []
    for d in jax.devices():
        try:
            stats = d.memory_stats()
        except Exception:
            stats = None
        if isinstance(stats, dict) and "bytes_in_use" in stats:
            vals.append(int(stats["bytes_in_use"]))
    if not vals:
        return None
    return sum(vals)


def _peak_hbm_bytes() -> int | None:
    peaks = []
    for d in jax.devices():
        try:
            stats = d.memory_stats()
        except Exception:
            stats = None
        if isinstance(stats, dict) and "peak_bytes_in_use" in stats:
            peaks.append(int(stats["peak_bytes_in_use"]))
    if not peaks:
        return None
    return sum(peaks)


def _estimate_kv_read_per_step(
    model_label: str,
    cfg: PhotonConfig | VanillaConfig,
    batch_size: int,
    avg_seq_len: float,
    elem_bytes: int,
) -> tuple[float, float]:
    """Return (analytical_kv_bytes_read_per_step, tokens_emitted_per_step)."""
    if model_label == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        kv_bytes = (
            2.0 * cfg.num_layers * batch_size * avg_seq_len * cfg.hidden_size * elem_bytes
        )
        return kv_bytes, float(batch_size)

    assert isinstance(cfg, PhotonConfig)
    L = cfg.num_levels
    meta = cfg.total_compression
    coarse_len = max(1.0, avg_seq_len / meta)
    coarse_dim = cfg.encoder_hidden_sizes[L]
    coarse_kv = (
        2.0
        * cfg.encoder_layers[L - 1]
        * batch_size
        * coarse_len
        * coarse_dim
        * elem_bytes
    )
    local_kv = sum(
        2.0
        * cfg.decoder_layers[c]
        * batch_size
        * (cfg.converter_prefix_lengths[c] + cfg.chunk_sizes[c] - 1)
        * cfg.decoder_hidden_sizes[c]
        * elem_bytes
        for c in range(L)
    )
    if model_label == "photon_recgen_parallel":
        return coarse_kv + local_kv, float(batch_size * meta)
    if model_label in ("photon_hiergen", "photon_hiergen_tf"):
        all_enc_kv = 0.0
        scale = 1
        for c in range(L):
            scale *= cfg.chunk_sizes[c]
            len_c = max(1.0, avg_seq_len / scale)
            kv_c = (
                2.0
                * cfg.encoder_layers[c]
                * batch_size
                * len_c
                * cfg.encoder_hidden_sizes[c + 1]
                * elem_bytes
            )
            all_enc_kv += kv_c / scale
        return all_enc_kv + local_kv, float(batch_size)
    return (coarse_kv / meta) + local_kv, float(batch_size)


def _estimate_weight_read_per_token(
    model_label: str,
    cfg: PhotonConfig | VanillaConfig,
    param_breakdown: dict,
    batch_size: int,
    elem_bytes: int,
) -> float:
    """Return amortized dense weight bytes read from HBM per generated token."""
    if model_label == "vanilla":
        total_params = sum(int(v) for v in param_breakdown.values())
        return (total_params * elem_bytes) / float(batch_size)

    assert isinstance(cfg, PhotonConfig)
    L = cfg.num_levels
    meta = cfg.total_compression
    lm_params = (
        int(param_breakdown["lm_head"])
        if int(param_breakdown["lm_head"]) > 0
        else int(param_breakdown["embed"])
    )
    lm_b = float(lm_params * elem_bytes)
    dec_b = [float(int(x) * elem_bytes) for x in param_breakdown["decoders"]]
    conv_b = [float(int(x) * elem_bytes) for x in param_breakdown["converters"]]
    enc_b = [float(int(x) * elem_bytes) for x in param_breakdown["encoder_levels"]]

    if model_label == "photon_recgen_parallel":
        # One meta-chunk emits B * meta tokens:
        # decoders[c] runs C_c steps (1 prefill + C_c - 1 decode),
        # lm_head runs C_0 steps, encoder[L-1] runs once,
        # converters[c] runs once at top level and twice (prefix_grid + next_prefix) below.
        total_meta = enc_b[L - 1] + lm_b * cfg.chunk_sizes[0]
        for c in range(L):
            total_meta += dec_b[c] * cfg.chunk_sizes[c]
            conv_calls = 1 if c == L - 1 else 2
            total_meta += conv_b[c] * conv_calls
        return total_meta / float(batch_size * meta)

    # Token-sequential (photon_recgen_seq or photon_hiergen_tf)
    per_tok_b1 = lm_b
    for c in range(L):
        dec_scale = math.prod(cfg.chunk_sizes[:c]) if c > 0 else 1
        conv_scale = math.prod(cfg.chunk_sizes[: c + 1])
        per_tok_b1 += dec_b[c] / dec_scale
        per_tok_b1 += conv_b[c] / conv_scale
    enc_levels = (
        range(L)
        if model_label in ("photon_hiergen", "photon_hiergen_tf")
        else [L - 1]
    )
    for c in enc_levels:
        enc_scale = math.prod(cfg.chunk_sizes[: c + 1])
        per_tok_b1 += enc_b[c] / enc_scale
    return per_tok_b1 / float(batch_size)


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _block_gemm_flops_per_token(
    dim: int,
    block_type: str,
    mlp_ratio: float,
    intermediate_size: int | None,
) -> float:
    if block_type == "llama":
        ffn_hidden = (
            intermediate_size
            if intermediate_size is not None
            else int(dim * mlp_ratio * 2 / 3)
        )
        ffn_mult = 3
    else:
        ffn_hidden = (
            intermediate_size
            if intermediate_size is not None
            else int(dim * mlp_ratio)
        )
        ffn_mult = 2
    return 2.0 * (4.0 * dim * dim + ffn_mult * dim * ffn_hidden)


def _estimate_decode_flops_per_token(
    model_label: str,
    cfg: PhotonConfig | VanillaConfig,
    avg_seq_len: float,
) -> float:
    """Analytical decode FLOPs per generated token (GEMM + attention dot-products)."""
    if model_label == "vanilla":
        assert isinstance(cfg, VanillaConfig)
        blk_flops = _block_gemm_flops_per_token(
            cfg.hidden_size, cfg.block_type, cfg.mlp_ratio, cfg.intermediate_size
        )
        gemm = cfg.num_layers * blk_flops + 2.0 * cfg.hidden_size * cfg.vocab_size
        attn = cfg.num_layers * 4.0 * cfg.hidden_size * avg_seq_len
        return gemm + attn

    assert isinstance(cfg, PhotonConfig)
    L = cfg.num_levels
    total = 2.0 * cfg.decoder_hidden_sizes[0] * cfg.vocab_size  # LM head
    for c in range(L):
        rate = 1.0 / math.prod(cfg.chunk_sizes[:c]) if c > 0 else 1.0
        d_c = cfg.decoder_hidden_sizes[c]
        blk_flops = _block_gemm_flops_per_token(
            d_c, cfg.block_type, cfg.mlp_ratio, cfg.intermediate_size
        )
        span = cfg.converter_prefix_lengths[c] + 0.5 * cfg.chunk_sizes[c]
        dec_flops = cfg.decoder_layers[c] * (blk_flops + 4.0 * d_c * span)
        # Converter expand amortized over chunk_sizes[c]
        conv_rate = 1.0 / math.prod(cfg.chunk_sizes[: c + 1])
        conv_flops = (
            2.0
            * cfg.decoder_hidden_sizes[c + 1]
            * cfg.converter_prefix_lengths[c]
            * d_c
        )
        total += rate * dec_flops + conv_rate * conv_flops

    active_enc_levels = (
        range(L) if model_label in ("photon_hiergen", "photon_hiergen_tf") else [L - 1]
    )
    for c in active_enc_levels:
        scale = math.prod(cfg.chunk_sizes[: c + 1])
        rate = 1.0 / scale
        d_enc = cfg.encoder_hidden_sizes[c + 1]
        blk_flops = _block_gemm_flops_per_token(
            d_enc, cfg.block_type, cfg.mlp_ratio, cfg.intermediate_size
        )
        enc_span = max(1.0, avg_seq_len / scale)
        enc_flops = cfg.encoder_layers[c] * (blk_flops + 4.0 * d_enc * enc_span)
        total += rate * enc_flops

    return total


def _run_cell(
    model_label: str,
    params,
    cfg: PhotonConfig | VanillaConfig,
    param_breakdown: dict,
    model_bytes: int,
    decode_active_model_bytes: int,
    batch_size: int,
    prompt_len: int,
    new_tokens: int,
    dtype: jnp.dtype,
    attn_backend: str,
    warmup: int,
    iters: int,
    mesh,
    profile,
    hourly_usd_override: float | None,
) -> dict:
    ids = shard_batch(_cell_prompts(batch_size, prompt_len, cfg.vocab_size), mesh)
    elem_bytes = int(jnp.dtype(dtype).itemsize)

    if model_label == "vanilla":
        assert isinstance(cfg, VanillaConfig)

        @jax.jit
        def jit_prefill(p, x):
            return vanilla_prefill(p, cfg, x, new_tokens, attn_backend=attn_backend)

        @jax.jit(donate_argnums=(2,))
        def jit_decode(p, logits, c):
            return vanilla_decode_scan(p, cfg, logits, c, new_tokens)

        for _ in range(warmup):
            last_logits, cache = jit_prefill(params, ids)
            jax.block_until_ready((last_logits, cache))
            toks, final_cache = jit_decode(params, last_logits, cache)
            jax.block_until_ready((toks, final_cache))
            del last_logits, cache, toks, final_cache

        if warmup > 0:
            last_logits, cache = jit_prefill(params, ids)
            jax.block_until_ready((last_logits, cache))
            del last_logits, cache

        prefill_times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            last_logits, cache = jit_prefill(params, ids)
            jax.block_until_ready((last_logits, cache))
            prefill_times.append(time.perf_counter() - t0)
            del last_logits, cache
        prefill_s = _median(prefill_times)

        decode_times = []
        mem = None
        live_hbm = None
        for it in range(iters):
            last_logits, cache = jit_prefill(params, ids)
            jax.block_until_ready((last_logits, cache))
            t0 = time.perf_counter()
            toks, final_cache = jit_decode(params, last_logits, cache)
            jax.block_until_ready((toks, final_cache))
            decode_times.append(time.perf_counter() - t0)
            if it == iters - 1:
                mem = memory_report(final_cache)
                live_hbm = _live_hbm_bytes()
            del last_logits, cache, toks, final_cache
        decode_s = _median(decode_times)
    else:
        assert isinstance(cfg, PhotonConfig)
        parallel = model_label == "photon_recgen_parallel"
        photon_mode = (
            "hiergen_teacher_forced"
            if model_label in ("photon_hiergen", "photon_hiergen_tf")
            else "recgen"
        )

        @jax.jit
        def jit_prefill(p, x):
            return hierarchical_prefill(
                p, cfg, x, new_tokens, mode=photon_mode, attn_backend=attn_backend
            )

        @jax.jit(donate_argnums=(1,))
        def jit_decode(p, c):
            return photon_decode(
                p,
                cfg,
                c,
                prompt_len,
                new_tokens,
                parallel_chunks=parallel,
                rebuild_final_dec_kv=True,
            )

        for _ in range(warmup):
            cache = jit_prefill(params, ids)
            jax.block_until_ready(cache)
            toks, final_cache = jit_decode(params, cache)
            jax.block_until_ready((toks, final_cache))
            del cache, toks, final_cache

        if warmup > 0:
            cache = jit_prefill(params, ids)
            jax.block_until_ready(cache)
            del cache

        prefill_times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            cache = jit_prefill(params, ids)
            jax.block_until_ready(cache)
            prefill_times.append(time.perf_counter() - t0)
            del cache
        prefill_s = _median(prefill_times)

        decode_times = []
        mem = None
        live_hbm = None
        for it in range(iters):
            cache = jit_prefill(params, ids)
            jax.block_until_ready(cache)
            t0 = time.perf_counter()
            toks, final_cache = jit_decode(params, cache)
            jax.block_until_ready((toks, final_cache))
            decode_times.append(time.perf_counter() - t0)
            if it == iters - 1:
                mem = memory_report(final_cache)
                live_hbm = _live_hbm_bytes()
            del cache, toks, final_cache
        decode_s = _median(decode_times)

    assert mem is not None
    prefill_tok_s = (batch_size * prompt_len) / prefill_s
    decode_tok_s = (batch_size * new_tokens) / decode_s
    total_s = prefill_s + decode_s
    total_tok_s = (batch_size * (prompt_len + new_tokens)) / total_s

    avg_seq = prompt_len + 0.5 * new_tokens
    kv_read, toks_per_step = _estimate_kv_read_per_step(
        model_label, cfg, batch_size, avg_seq, elem_bytes
    )
    weight_read_per_tok = _estimate_weight_read_per_token(
        model_label, cfg, param_breakdown, batch_size, elem_bytes
    )
    flops_per_tok = _estimate_decode_flops_per_token(model_label, cfg, avg_seq)
    eff = compute_efficiency_metrics(
        decode_tok_s=decode_tok_s,
        state_bytes_per_sample=mem["state_bytes_per_sample"],
        model_bytes=decode_active_model_bytes,
        kv_bytes_read_per_step=kv_read,
        tokens_per_step=toks_per_step,
        profile=profile,
        hourly_usd_override=hourly_usd_override,
        flops_per_token=flops_per_tok,
        weight_bytes_per_token=weight_read_per_tok,
    )
    return {
        "status": "ok",
        "model": model_label,
        "generation_schedule": GENERATION_SCHEDULES[model_label],
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "total_s": total_s,
        "ttft_ms": prefill_s * 1000.0,
        "total_ms": total_s * 1000.0,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "total_tok_s": total_tok_s,
        "model_bytes": model_bytes,
        "decode_active_model_bytes": decode_active_model_bytes,
        "amortized_weight_bytes_per_token": weight_read_per_tok,
        "live_hbm_bytes": live_hbm,
        "peak_hbm_bytes": _peak_hbm_bytes(),
        **mem,
        **eff,
    }


def _annotate_vs_vanilla(rows: list[dict]) -> None:
    vanilla_lookup = {
        (r["regime"], r["batch_size"]): r
        for r in rows
        if r["model"] == "vanilla" and r.get("status") == "ok"
    }
    for r in rows:
        if r.get("status") != "ok":
            continue
        v = vanilla_lookup.get((r["regime"], r["batch_size"]))
        if v is None or r["model"] == "vanilla":
            r["ttft_speedup"] = 1.0 if r["model"] == "vanilla" else None
            r["decode_speedup"] = 1.0 if r["model"] == "vanilla" else None
            r["total_speedup"] = 1.0 if r["model"] == "vanilla" else None
            r["kv_reduction_pct"] = 0.0 if r["model"] == "vanilla" else None
            continue
        r["ttft_speedup"] = v["ttft_ms"] / max(r["ttft_ms"], 1e-12)
        r["decode_speedup"] = r["decode_tok_s"] / max(v["decode_tok_s"], 1e-12)
        r["total_speedup"] = v["total_ms"] / max(r["total_ms"], 1e-12)
        r["kv_reduction_pct"] = (
            1.0 - r["state_bytes_per_sample"] / max(v["state_bytes_per_sample"], 1e-12)
        ) * 100.0


def _format_markdown_table(rows: list[dict]) -> str:
    header = (
        "| Regime | Ctx+Gen | Batch | Model | TTFT (ms) | Decode tok/s | "
        "Total (ms) | State MiB/sample (KV red) | Peak HBM (GiB) | MXU % | "
        "TPM | K tok/$ | $/1M tok |"
    )
    sep = "|" + "|".join(["---"] * 13) + "|"
    lines = [header, sep]

    for r in rows:
        reg = r["regime"]
        span = f"{r['prompt_len']}+{r['new_tokens']}"
        b = r["batch_size"]
        m = r["model"]
        if r.get("status") != "ok":
            status_lbl = "OOM (skipped)" if r.get("status") == "oom_skipped" else "OOM"
            lines.append(
                f"| {reg} | {span} | {b} | {m} | {status_lbl} | - | - | - | - | - | - | - | - |"
            )
            continue
        state_mib = r["state_bytes_per_sample"] / (1024**2)
        k_tok_usd = r["tokens_per_dollar"] / 1e3
        peak_hbm = (
            f"{r['peak_hbm_bytes'] / (1024**3):.2f}"
            if r.get("peak_hbm_bytes") is not None
            else "-"
        )
        mxu_pct = f"{r['mxu_utilization'] * 100.0:.2f}%"

        ttft_s = f"{r['ttft_ms']:.2f}"
        dec_s = f"{r['decode_tok_s']:.1f}"
        tot_s = f"{r['total_ms']:.2f}"
        kv_s = f"{state_mib:.3f}"

        if m != "vanilla" and r.get("ttft_speedup") is not None:
            ttft_s += f" ({r['ttft_speedup']:.2f}x)"
            dec_s += f" ({r['decode_speedup']:.2f}x)"
            tot_s += f" ({r['total_speedup']:.2f}x)"
            kv_s += f" ({r['kv_reduction_pct']:+.1f}%)"

        lines.append(
            f"| {reg} | {span} | {b} | {m} | {ttft_s} | {dec_s} | "
            f"{tot_s} | {kv_s} | {peak_hbm} | {mxu_pct} | {r['tpm_state']:.2f} | "
            f"{k_tok_usd:.1f} | ${r['usd_per_1m_tokens']:.4f} |"
        )
    return "\n".join(lines)


def _build_payload(
    args: argparse.Namespace,
    profile,
    model_param_counts: dict[str, int],
    rows: list[dict],
) -> dict:
    return {
        "scale": args.scale,
        "dtype": args.dtype,
        "attn_backend": args.attn_backend,
        "devices": [str(d) for d in jax.devices()],
        "hardware_profile": {
            "name": profile.name,
            "hourly_usd": (
                args.hourly_usd if args.hourly_usd is not None else profile.hourly_usd
            ),
            "hbm_gib": profile.hbm_gib,
            "hbm_bw_gb_s": profile.hbm_bw_gb_s,
            "peak_tflops_bf16": profile.peak_tflops_bf16,
            "num_chips": profile.num_chips,
        },
        "param_counts": model_param_counts,
        "results": rows,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description="PHOTON vs Vanilla TPU inference benchmark"
    )
    parser.add_argument(
        "--scale",
        choices=["tiny", "paper600m", "paper900m", "paper1200m", "tpu600m"],
        default="tiny",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(ALL_MODELS),
        default=list(DEFAULT_MODELS),
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=list(REGIMES.keys()),
        default=["pf", "de"],
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument(
        "--attn-backend",
        choices=["auto", "pallas", "cudnn", "chunked_xla", "xla"],
        default="auto",
    )
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--hardware-profile", type=str, default=None)
    parser.add_argument("--hourly-usd", type=float, default=None)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing --out JSON file, skipping completed cells.",
    )
    args = parser.parse_args(argv)

    dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    photon_cfg, vanilla_cfg = build_scale_configs(args.scale)
    mesh = make_data_parallel_mesh()
    profile = detect_hardware_profile(args.hardware_profile)

    rows: list[dict] = []
    model_param_counts: dict[str, int] = {}
    if args.resume and args.out is not None and Path(args.out).exists():
        prev = json.loads(Path(args.out).read_text())
        rows = list(prev.get("results", []))
        model_param_counts = dict(prev.get("param_counts", {}))
    seen_keys = {(r["model"], r["regime"], r["batch_size"]) for r in rows}
    sorted_batches = sorted(args.batch_sizes)

    def _checkpoint_out() -> None:
        if args.out is not None:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            _annotate_vs_vanilla(rows)
            out_path.write_text(
                json.dumps(_build_payload(args, profile, model_param_counts, rows), indent=2)
            )

    for model_label in args.models:
        if all(
            (model_label, reg, b) in seen_keys
            for reg in args.regimes
            for b in sorted_batches
        ):
            print(f"  [{args.scale}] {model_label} -> all cells cached, skipping", flush=True)
            continue

        cfg = vanilla_cfg if model_label == "vanilla" else photon_cfg
        key = jax.random.PRNGKey(0)
        if model_label == "vanilla":
            params = init_vanilla_params(key, cfg, dtype=dtype)
        else:
            params = init_photon_params(key, cfg, dtype=dtype)
        params = replicate_params(params, mesh)
        pinfo = count_params(params)
        pcount = pinfo["total"]
        param_breakdown = pinfo["breakdown"]
        model_param_counts[model_label] = pcount
        elem_bytes = int(jnp.dtype(dtype).itemsize)
        model_bytes = pcount * elem_bytes
        if model_label in ("vanilla", "photon_hiergen", "photon_hiergen_tf"):
            decode_active_bytes = model_bytes
        else:
            decode_active_bytes = count_recgen_decode_params(params) * elem_bytes

        for regime in args.regimes:
            prompt_len, new_tokens = REGIMES[regime]
            prior_oom = [
                r["batch_size"]
                for r in rows
                if r["model"] == model_label
                and r["regime"] == regime
                and r.get("status") in ("oom", "oom_skipped")
            ]
            min_oom_b = min(prior_oom) if prior_oom else None

            for idx, batch_size in enumerate(sorted_batches):
                if (model_label, regime, batch_size) in seen_keys:
                    continue
                if min_oom_b is not None and batch_size >= min_oom_b:
                    rows.append(
                        {
                            "status": "oom_skipped",
                            "model": model_label,
                            "regime": regime,
                            "batch_size": batch_size,
                            "prompt_len": prompt_len,
                            "new_tokens": new_tokens,
                        }
                    )
                    seen_keys.add((model_label, regime, batch_size))
                    _checkpoint_out()
                    continue

                try:
                    res = _run_cell(
                        model_label=model_label,
                        params=params,
                        cfg=cfg,
                        param_breakdown=param_breakdown,
                        model_bytes=model_bytes,
                        decode_active_model_bytes=decode_active_bytes,
                        batch_size=batch_size,
                        prompt_len=prompt_len,
                        new_tokens=new_tokens,
                        dtype=dtype,
                        attn_backend=args.attn_backend,
                        warmup=args.warmup,
                        iters=args.iters,
                        mesh=mesh,
                        profile=profile,
                        hourly_usd_override=args.hourly_usd,
                    )
                except Exception as exc:
                    msg = str(exc)
                    if (
                        "RESOURCE_EXHAUSTED" in msg
                        or "Out of memory" in msg
                        or "OOM" in msg
                        or "XlaRuntimeError" in msg
                    ):
                        res = {
                            "status": "oom",
                            "model": model_label,
                            "batch_size": batch_size,
                            "prompt_len": prompt_len,
                            "new_tokens": new_tokens,
                            "error": msg[:300],
                        }
                    else:
                        raise
                finally:
                    jax.clear_caches()
                    gc.collect()

                res["regime"] = regime
                rows.append(res)
                seen_keys.add((model_label, regime, batch_size))

                if res.get("status") == "ok":
                    live_str = (
                        f", live_hbm={res['live_hbm_bytes'] / (1024**3):.2f} GiB"
                        if res.get("live_hbm_bytes") is not None
                        else ""
                    )
                    peak_str = (
                        f", peak_hbm={res['peak_hbm_bytes'] / (1024**3):.2f} GiB"
                        if res.get("peak_hbm_bytes") is not None
                        else ""
                    )
                    print(
                        f"  [{args.scale}] {model_label} | {regime} ({prompt_len}+{new_tokens}) "
                        f"| B={batch_size} -> TTFT={res['ttft_ms']:.1f}ms, "
                        f"dec={res['decode_tok_s']:.1f} tok/s, "
                        f"MXU={res['mxu_utilization']*100:.2f}%{live_str}{peak_str}",
                        flush=True,
                    )
                    _checkpoint_out()
                else:
                    print(
                        f"  [{args.scale}] {model_label} | {regime} ({prompt_len}+{new_tokens}) "
                        f"| B={batch_size} -> OOM (skipping larger batches)",
                        flush=True,
                    )
                    for rem_b in sorted_batches[idx + 1 :]:
                        if (model_label, regime, rem_b) not in seen_keys:
                            rows.append(
                                {
                                    "status": "oom_skipped",
                                    "model": model_label,
                                    "regime": regime,
                                    "batch_size": rem_b,
                                    "prompt_len": prompt_len,
                                    "new_tokens": new_tokens,
                                }
                            )
                            seen_keys.add((model_label, regime, rem_b))
                    _checkpoint_out()
                    break

        del params
        jax.clear_caches()
        gc.collect()
        _checkpoint_out()

    _annotate_vs_vanilla(rows)
    payload = _build_payload(args, profile, model_param_counts, rows)

    print(
        f"\nScale: {args.scale} | Profile: {profile.name} | "
        f"Attn: {args.attn_backend} | Devices: {len(jax.devices())}x {jax.devices()[0].device_kind}"
    )
    print(
        "Note: photon_hiergen_tf uses training-consistent hiergen_teacher_forced "
        "(distinct from paper Def. B.2 hiergen_paper) and is reported separately from autonomous RecGen."
    )
    print(_format_markdown_table(rows))

    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved benchmark results to {out_path}")

    return payload


if __name__ == "__main__":
    main()
