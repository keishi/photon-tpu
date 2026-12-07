#!/usr/bin/env python
"""RTX 5080 baseline performance benchmark & component profile for PHOTON-JP 250M.

Supports running PyTorch (eager or torch.compile via an isolated CUDA venv) and
JAX (via the project venv) on the exact same checkpoint, prompts, and HierGen
configuration, merging results into a shared JSON report.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_REPO = "ChiTako/unofficial-photon-repro-ja-250m-v4-2b"
PINNED_REV = "f522988ff2f4db51a7bb04ab3c593f1d4c4f7bac"
PINNED_SHA256 = "760cc776d63dd6f4c0c348ee0837feca26155684298fa3d2e608bbf39f7536b6"

SAMPLE_JA_SEED = (
    "東京は日本の首都であり、政治・経済・文化の中心地として世界有数の大都市圏を形成している。"
    "深層学習や階層型自己回帰モデルの研究開発も国内外で活発に進められており、計算効率とメモリ効率の両立が"
    "重要な技術的課題となっている。日本語テキストを高速かつ高精度に処理できる基盤モデルの構築は、"
    "産業応用と学術研究の双方において高い価値を持つ。"
)

NATIVE_MATRIX = [
    # (batch_size, prompt_len, gen_len, crosses_1024_during_decode)
    (1, 128, 128, False),
    (4, 128, 128, False),
    (8, 128, 128, False),
    (16, 128, 128, False),
    (1, 512, 128, False),
    (4, 512, 128, False),
    (8, 512, 128, False),
    (16, 512, 128, False),
    (1, 128, 512, False),
    (4, 128, 512, False),
    (8, 128, 512, False),
    (16, 128, 512, False),
    (1, 512, 512, False),
    (4, 512, 512, False),
    (8, 512, 512, False),
    (16, 512, 512, False),
    (1, 1024, 128, True),
    (4, 1024, 128, True),
    (8, 1024, 128, True),
    (16, 1024, 128, True),
]

EXTENDED_MATRIX = [
    (1, 2048, 128),
    (4, 2048, 128),
    (1, 4096, 128),
    (4, 4096, 128),
    (1, 8192, 128),
    (4, 8192, 128),
]

NATIVE_B32_MATRIX = [
    (32, 128, 128, False),
    (32, 512, 128, False),
    (32, 128, 512, False),
    (32, 512, 512, False),
    (32, 1024, 128, True),
]

EXTENDED_OPT_EXTRA = [
    (16, 4096, 128),
    (16, 8192, 128),
]

CHUNK_STREAM_MATRIX = [
    (1, 128, 128, False),
    (1, 512, 128, False),
    (4, 512, 128, False),
    (16, 512, 128, False),
]


def _make_prompt_ids(tok, batch_size: int, prompt_len: int) -> list[list[int]]:
    base = tok.encode(SAMPLE_JA_SEED, add_special_tokens=False).ids
    rep = (base * ((prompt_len // len(base)) + 2))[:prompt_len]
    return [list(rep) for _ in range(batch_size)]


def _merge_json(out_path: Path, key: str, payload: Any) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        data = json.loads(out_path.read_text())
    else:
        data = {"checkpoint": PINNED_REPO, "revision": PINNED_REV}
    data[key] = payload
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def _effective_active_bytes_per_token(cfg_dict: dict[str, Any] | None = None) -> int:
    # 99,768,856 active BF16 params -> 2 bytes each (~199.54 MB)
    return 99_768_856 * 2


def _run_torch_backend(mode: str, scala_ref: Path, out_path: Path, n_trials: int) -> None:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    sys.path.insert(0, str(scala_ref))
    from scala.infer.generate import GenerationConfig, ScalaGenerator
    from scala.model.config import ScalaConfig
    from scala.model.hierarchy import ScalaForCausalLM
    from scala.model.loading import load_state_dict_compat

    device = "cuda"
    t_load0 = time.perf_counter()
    cfg_p = hf_hub_download(PINNED_REPO, "model_config.json", revision=PINNED_REV, local_files_only=True)
    st_p = hf_hub_download(PINNED_REPO, "model.safetensors", revision=PINNED_REV, local_files_only=True)
    tok_p = hf_hub_download(PINNED_REPO, "tokenizer.json", revision=PINNED_REV, local_files_only=True)
    cfg = ScalaConfig.load(cfg_p)
    model = ScalaForCausalLM(cfg)
    sd = load_file(st_p)
    load_state_dict_compat(model, sd, extra_optional=("lm_head.weight",), verbose=False)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    tok = Tokenizer.from_file(tok_p)

    # Resident weights (counting unique parameters; lm_head tied to embed)
    seen_ptrs = set()
    weight_bytes = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            weight_bytes += p.numel() * p.element_size()

    compile_status = "eager"
    t_comp_wrap0 = time.perf_counter()
    if mode == "torch_compile":
        compile_status = "compiled_submodules"
        try:
            for lv in model.levels:
                lv.chunker = torch.compile(lv.chunker, dynamic=True)
                lv.converter = torch.compile(lv.converter, dynamic=True)
                lv.encoder.layers = torch.nn.ModuleList(
                    [torch.compile(blk, dynamic=True) for blk in lv.encoder.layers]
                )
                lv.decoder.layers = torch.nn.ModuleList(
                    [torch.compile(blk, dynamic=True) for blk in lv.decoder.layers]
                )
            model.final_norm = torch.compile(model.final_norm, dynamic=True)
            model.lm_head = torch.compile(model.lm_head, dynamic=True)
        except Exception as exc:  # noqa: BLE001
            compile_status = f"compile_failed: {exc}"
    wrap_s = time.perf_counter() - t_comp_wrap0

    gen = ScalaGenerator(model, device=device, dtype=torch.bfloat16, speculative=False)

    def _bench_one(b: int, p_len: int, g_len: int, tag: str, crosses_1024: bool) -> dict[str, Any]:
        ids_list = _make_prompt_ids(tok, b, p_len)
        prompt = torch.tensor(ids_list, dtype=torch.long, device=device)
        gcfg = GenerationConfig(
            max_new_tokens=g_len,
            greedy=True,
            mode="hiergen",
            eos_token_id=None,
        )
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            t_w0 = time.perf_counter()
            out_w = gen.generate(prompt, gcfg)
            torch.cuda.synchronize()
            warmup_s = time.perf_counter() - t_w0
            sample_out = out_w[0, p_len : p_len + 16].detach().cpu().tolist()

            prefills, decodes, kv_bytes_list, peak_alloc_list = [], [], [], []
            for _ in range(n_trials):
                torch.cuda.reset_peak_memory_stats()
                out = gen.generate(prompt, gcfg)
                torch.cuda.synchronize()
                st = gen.stats
                prefills.append(st["prefill_s"])
                decodes.append(st["decode_s"])
                kv_bytes_list.append(st["kv_cache_bytes"])
                peak_alloc_list.append(float(torch.cuda.max_memory_allocated()))
                del out

            pre_s = statistics.median(prefills)
            dec_s = statistics.median(decodes)
            ms_per_tok = 1000.0 * dec_s / max(b * g_len, 1)
            dec_tok_s = (b * g_len) / max(dec_s, 1e-9)
            pre_tok_s = (b * p_len) / max(pre_s, 1e-9)
            kv_alloc = statistics.median(kv_bytes_list)
            # Active fraction inside pre-allocated (p_len + g_len + 16) encoder cache
            cap_tot = p_len + g_len + 16
            kv_active = kv_alloc * ((p_len + g_len) / max(cap_tot, 1))
            active_bytes_step = _effective_active_bytes_per_token() + kv_active * (
                1.0 / 4.0
            )
            eff_bw_gbs = (active_bytes_step / max(dec_s / g_len, 1e-9)) / 1e9
            row = {
                "tag": tag,
                "batch_size": b,
                "prompt_len": p_len,
                "gen_len": g_len,
                "crosses_1024": crosses_1024,
                "status": "ok",
                "warmup_compile_s": warmup_s,
                "prefill_ms": pre_s * 1000.0,
                "ttft_est_ms": pre_s * 1000.0 + dec_s * 1000.0 / max(g_len, 1),
                "prefill_tok_s": pre_tok_s,
                "decode_s": dec_s,
                "decode_tok_s": dec_tok_s,
                "per_req_ms_per_tok": 1000.0 * dec_s / max(g_len, 1),
                "amortized_ms_per_tok": ms_per_tok,
                "kv_alloc_bytes": kv_alloc,
                "kv_active_bytes": kv_active,
                "peak_allocated_mib": statistics.median(peak_alloc_list) / (1024.0 ** 2),
                "eff_decode_bw_gbs": eff_bw_gbs,
                "first_16_generated_ids": sample_out,
            }
        except Exception as exc:  # noqa: BLE001
            row = {
                "tag": tag,
                "batch_size": b,
                "prompt_len": p_len,
                "gen_len": g_len,
                "crosses_1024": crosses_1024,
                "status": "error",
                "error": str(exc).splitlines()[0][:240],
            }
            torch.cuda.empty_cache()
        print(
            f"[{mode}] B={b:2d} P={p_len:4d} G={g_len:3d} ({tag:8s}): "
            + (
                f"dec={row['decode_tok_s']:7.1f} tok/s ({row['per_req_ms_per_tok']:6.2f} ms/step) | "
                f"pre={row['prefill_ms']:6.2f}ms | peak={row['peak_allocated_mib']:6.1f} MiB"
                if row["status"] == "ok"
                else f"ERROR {row['error']}"
            ),
            flush=True,
        )
        return row

    native_rows = [
        _bench_one(b, p, g, "native", cr) for (b, p, g, cr) in NATIVE_MATRIX
    ]
    extended_rows = [
        _bench_one(b, p, g, "extended", True) for (b, p, g) in EXTENDED_MATRIX
    ]
    payload = {
        "backend": mode,
        "torch_version": torch.__version__,
        "device_name": torch.cuda.get_device_name(0),
        "compile_status": compile_status,
        "load_s": load_s,
        "compile_wrap_s": wrap_s,
        "resident_weight_bytes": weight_bytes,
        "native": native_rows,
        "extended": extended_rows,
    }
    _merge_json(out_path, mode, payload)
    print(f"Saved {mode} results to {out_path}", flush=True)


def _run_jax_backend(
    out_path: Path,
    n_trials: int,
    *,
    backend_key: str = "jax",
    execution_mode: str = "host_baseline",
    moe_dispatch: str = "ragged_dot",
    prefill_attn: str = "xla",
    include_b32: bool = False,
    include_ext_b16: bool = False,
) -> None:
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from photon_tpu.photon_jp import (
        load_photon_jp_checkpoint,
        photon_jp_hiergen_generate,
    )

    t_load0 = time.perf_counter()
    loaded = load_photon_jp_checkpoint(
        PINNED_REPO, revision=PINNED_REV, dtype=jnp.bfloat16, verify_sha256=False, local_files_only=True
    )
    jax.block_until_ready(loaded.params)
    load_s = time.perf_counter() - t_load0

    # Unique weight bytes (embed is tied)
    weight_bytes = sum(
        int(x.size) * x.dtype.itemsize for x in jax.tree_util.tree_leaves(loaded.params)
    )
    dev = jax.devices()[0]

    def _bench_one(b: int, p_len: int, g_len: int, tag: str, crosses_1024: bool) -> dict[str, Any]:
        ids_list = _make_prompt_ids(loaded.tokenizer, b, p_len)
        prompt = jnp.asarray(ids_list, dtype=jnp.int32)
        gen_kwargs = dict(
            max_new_tokens=g_len,
            greedy=True,
            eos_token_id=None,
            use_latent_mla=True,
            execution_mode=execution_mode,
            moe_dispatch=moe_dispatch,
            prefill_attn=prefill_attn,
        )
        try:
            mem_before = dev.memory_stats() or {}
            t_w0 = time.perf_counter()
            out_w, _ = photon_jp_hiergen_generate(loaded.params, loaded.config, prompt, **gen_kwargs)
            jax.block_until_ready(out_w)
            warmup_s = time.perf_counter() - t_w0
            sample_out = [int(x) for x in jax.device_get(out_w[0, p_len : p_len + 16])]
            del out_w

            prefills, decodes, kv_allocs, kv_actives, live_bytes_after = [], [], [], [], []
            for _ in range(n_trials):
                out, st = photon_jp_hiergen_generate(loaded.params, loaded.config, prompt, **gen_kwargs)
                jax.block_until_ready(out)
                prefills.append(st["prefill_s"])
                decodes.append(st["decode_s"])
                kv_allocs.append(st["kv_cache_bytes"])
                kv_actives.append(st["kv_cache_active_bytes"])
                del out
                ms_after = dev.memory_stats() or {}
                live_bytes_after.append(float(ms_after.get("bytes_in_use", 0)))

            pre_s = statistics.median(prefills)
            dec_s = statistics.median(decodes)
            kv_alloc = statistics.median(kv_allocs)
            kv_active = statistics.median(kv_actives)
            ms_end = dev.memory_stats() or {}
            active_bytes_step = _effective_active_bytes_per_token() + kv_active * 0.25
            eff_bw_gbs = (active_bytes_step / max(dec_s / g_len, 1e-9)) / 1e9
            row = {
                "tag": tag,
                "batch_size": b,
                "prompt_len": p_len,
                "gen_len": g_len,
                "crosses_1024": crosses_1024,
                "status": "ok",
                "warmup_compile_s": warmup_s,
                "prefill_ms": pre_s * 1000.0,
                "ttft_est_ms": pre_s * 1000.0 + dec_s * 1000.0 / max(g_len, 1),
                "prefill_tok_s": (b * p_len) / max(pre_s, 1e-9),
                "decode_s": dec_s,
                "decode_tok_s": (b * g_len) / max(dec_s, 1e-9),
                "per_req_ms_per_tok": 1000.0 * dec_s / max(g_len, 1),
                "amortized_ms_per_tok": 1000.0 * dec_s / max(b * g_len, 1),
                "kv_alloc_bytes": kv_alloc,
                "kv_active_bytes": kv_active,
                "live_bytes_before_mib": float(mem_before.get("bytes_in_use", 0)) / (1024.0 ** 2),
                "live_bytes_after_mib": statistics.median(live_bytes_after) / (1024.0 ** 2),
                "process_cumulative_peak_mib": float(ms_end.get("peak_bytes_in_use", 0)) / (1024.0 ** 2),
                "eff_decode_bw_gbs": eff_bw_gbs,
                "first_16_generated_ids": sample_out,
            }
        except Exception as exc:  # noqa: BLE001
            row = {
                "tag": tag,
                "batch_size": b,
                "prompt_len": p_len,
                "gen_len": g_len,
                "crosses_1024": crosses_1024,
                "status": "error",
                "error": str(exc).splitlines()[0][:240],
            }
        gc.collect()
        print(
            f"[{backend_key}] B={b:2d} P={p_len:4d} G={g_len:3d} ({tag:8s}): "
            + (
                f"dec={row['decode_tok_s']:7.1f} tok/s ({row['per_req_ms_per_tok']:6.2f} ms/step) | "
                f"pre={row['prefill_ms']:6.2f}ms | kv={row['kv_alloc_bytes']/1024:6.1f}KiB"
                if row["status"] == "ok"
                else f"ERROR {row['error']}"
            ),
            flush=True,
        )
        return row

    native_cfg = list(NATIVE_MATRIX) + (list(NATIVE_B32_MATRIX) if include_b32 else [])
    ext_cfg = list(EXTENDED_MATRIX) + (list(EXTENDED_OPT_EXTRA) if include_ext_b16 else [])
    native_rows = [_bench_one(b, p, g, "native", cr) for (b, p, g, cr) in native_cfg]
    extended_rows = [_bench_one(b, p, g, "extended", True) for (b, p, g) in ext_cfg]

    payload = {
        "backend": backend_key,
        "execution_mode": execution_mode,
        "moe_dispatch": moe_dispatch,
        "prefill_attn": prefill_attn,
        "jax_version": jax.__version__,
        "device_name": str(dev),
        "load_s": load_s,
        "resident_weight_bytes": weight_bytes,
        "native": native_rows,
        "extended": extended_rows,
    }
    _merge_json(out_path, backend_key, payload)
    print(f"Saved {backend_key} results to {out_path}", flush=True)


def _run_profile_jax(out_path: Path) -> None:
    """Component-level RTX 5080 kernel & MoE dispatch breakdown at B=1 and B=16."""
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from photon_tpu.photon_jp import (
        alloc_hiergen_cache,
        load_photon_jp_checkpoint,
    )
    from photon_tpu.photon_jp.mla import rms_norm
    from photon_tpu.photon_jp.model import (
        _make_runtime_fns,
        chunker_forward,
        converter_forward,
        project_logits,
        stack_forward,
    )
    from photon_tpu.photon_jp.moe import MoEParams, moe_forward, router_forward, swiglu_forward

    loaded = load_photon_jp_checkpoint(
        PINNED_REPO, revision=PINNED_REV, dtype=jnp.bfloat16, verify_sha256=False, local_files_only=True
    )
    params, cfg = loaded.params, loaded.config

    def _time_fn(fn, args, warmup=5, iters=30) -> float:
        for _ in range(warmup):
            out = fn(*args)
            jax.block_until_ready(out)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn(*args)
            jax.block_until_ready(out)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(statistics.median(times))

    def _time_device_fori(step_fn, static_args, init_scalar: jax.Array, n_loop: int = 50) -> float:
        """Measure pure on-device kernel time (no per-call host sync)."""
        @jax.jit
        def _loop(s_args, c0):
            def _body(i, carry):
                return step_fn(s_args, carry, i)
            return jax.lax.fori_loop(0, n_loop, _body, c0)

        for _ in range(3):
            out = _loop(static_args, init_scalar)
            jax.block_until_ready(out)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            out = _loop(static_args, init_scalar)
            jax.block_until_ready(out)
            times.append(((time.perf_counter() - t0) * 1000.0) / n_loop)
        return float(statistics.median(times))

    def _gather_moe_forward(moe_p: MoEParams, moe_cfg, x: jax.Array) -> jax.Array:
        """Reference B=1 / low-batch gather+matmul MoE (avoids padded ragged_dot over 96 experts)."""
        b, s, d = x.shape
        flat = x.reshape((-1, d))
        topk_idx, topk_gate, _ = router_forward(moe_p.router, moe_cfg, flat)
        inter = moe_cfg.expert_inter_size
        w_gu = moe_p.experts.w_gate_up.astype(flat.dtype)[topk_idx]  # [N, K, D, 2*inter]
        w_dn = moe_p.experts.w_down.astype(flat.dtype)[topk_idx]     # [N, K, inter, D]
        gu = jnp.einsum("nd,nkdh->nkh", flat, w_gu)
        h = jax.nn.silu(gu[..., :inter]) * gu[..., inter:]
        y_k = jnp.einsum("nkh,nkhd->nkd", h, w_dn)
        y = jnp.einsum("nkd,nk->nd", y_k, topk_gate.astype(flat.dtype)).reshape((b, s, d))
        if moe_p.shared is not None:
            y = y + swiglu_forward(moe_p.shared, x)
        return y

    results: dict[str, Any] = {}
    c0 = jnp.asarray(0.0, dtype=jnp.float32)
    for b in (1, 16):
        key = f"B{b}"
        x_tok = jax.random.normal(jax.random.PRNGKey(10 + b), (b, 1, cfg.d_token), dtype=jnp.bfloat16)
        x_h = jax.random.normal(jax.random.PRNGKey(20 + b), (b, cfg.d_token), dtype=jnp.bfloat16)

        j_lm = jax.jit(
            lambda p, h: jnp.argmax(
                project_logits(p, rms_norm(h, p.final_norm, eps=1e-6)).astype(jnp.float32), axis=-1
            )
        )
        lm_sync_ms = _time_fn(j_lm, (params, x_h))
        lm_dev_ms = _time_device_fori(
            lambda sa, c, _i: jnp.argmax(
                project_logits(
                    sa[0],
                    rms_norm(
                        sa[1] + c.astype(jnp.bfloat16) * 1e-6,
                        sa[0].final_norm,
                        eps=1e-6,
                    ),
                ).astype(jnp.float32),
                axis=-1,
            ).sum().astype(jnp.float32) * 1e-7,
            (params, x_h),
            c0,
        )

        # Compare L0 dec layer 1 MoE (E=96, K=3), L0 enc layer 1 MoE (E=96, K=4), L1 dec layer 1 MoE (E=24, K=3)
        moe_comp = {}
        for tag, moe_blk, moe_cfg in (
            ("L0_dec_E96_K3", params.levels[0].decoder.layers[1].ffn, cfg.levels[0].decoder.moe),
            ("L0_enc_E96_K4", params.levels[0].encoder.layers[1].ffn, cfg.levels[0].encoder.moe),
            ("L1_dec_E24_K3", params.levels[1].decoder.layers[1].ffn, cfg.levels[1].decoder.moe),
        ):
            assert isinstance(moe_blk, MoEParams)
            j_rt = jax.jit(lambda m, x: router_forward(m.router, moe_cfg, x.reshape((-1, cfg.d_token))))
            j_rag = jax.jit(lambda m, x: moe_forward(m, moe_cfg, x))
            j_gat = jax.jit(lambda m, x: _gather_moe_forward(m, moe_cfg, x))
            rt_ms = _time_fn(j_rt, (moe_blk, x_tok))
            rag_ms = _time_fn(j_rag, (moe_blk, x_tok))
            gat_ms = _time_fn(j_gat, (moe_blk, x_tok))
            rt_dev_ms = _time_device_fori(
                lambda sa, c, _i, _mc=moe_cfg: router_forward(
                    sa[0].router, _mc, (sa[1] + c.astype(jnp.bfloat16) * 1e-6).reshape((-1, cfg.d_token))
                )[1].sum().astype(jnp.float32) * 1e-7,
                (moe_blk, x_tok),
                c0,
            )
            rag_dev_ms = _time_device_fori(
                lambda sa, c, _i, _mc=moe_cfg: moe_forward(
                    sa[0], _mc, sa[1] + c.astype(jnp.bfloat16) * 1e-6
                )[:, 0, 0].sum().astype(jnp.float32) * 1e-7,
                (moe_blk, x_tok),
                c0,
            )
            gat_dev_ms = _time_device_fori(
                lambda sa, c, _i, _mc=moe_cfg: _gather_moe_forward(
                    sa[0], _mc, sa[1] + c.astype(jnp.bfloat16) * 1e-6
                )[:, 0, 0].sum().astype(jnp.float32) * 1e-7,
                (moe_blk, x_tok),
                c0,
            )
            max_diff = float(
                jnp.max(
                    jnp.abs(
                        j_rag(moe_blk, x_tok).astype(jnp.float32)
                        - j_gat(moe_blk, x_tok).astype(jnp.float32)
                    )
                )
            )
            moe_comp[tag] = {
                "router_sync_ms": rt_ms,
                "ragged_dot_sync_ms": rag_ms,
                "direct_gather_sync_ms": gat_ms,
                "router_device_ms": rt_dev_ms,
                "ragged_dot_device_ms": rag_dev_ms,
                "direct_gather_device_ms": gat_dev_ms,
                "max_abs_diff": max_diff,
            }

        # Context-dependent components at P=256 (16 L1 units) and P=4096 (256 L1 units)
        ctx_rows = {}
        for p_ctx in (256, 4096):
            c_lat = alloc_hiergen_cache(cfg, b, p_ctx + 128, jnp.bfloat16, use_latent_mla=True)
            c_exp = alloc_hiergen_cache(cfg, b, p_ctx + 128, jnp.bfloat16, use_latent_mla=False)

            dec0_empty = (
                jnp.zeros((cfg.levels[0].decoder.n_layers, b, cfg.levels[0].decoder.attention.n_kv_heads, 8, 64), dtype=jnp.bfloat16),
                jnp.zeros((cfg.levels[0].decoder.n_layers, b, cfg.levels[0].decoder.attention.n_kv_heads, 8, 64), dtype=jnp.bfloat16),
            )
            dec1_empty = (
                jnp.zeros((cfg.levels[1].decoder.n_layers, b, cfg.levels[1].decoder.attention.n_kv_heads, 8, 64), dtype=jnp.bfloat16),
                jnp.zeros((cfg.levels[1].decoder.n_layers, b, cfg.levels[1].decoder.attention.n_kv_heads, 8, 64), dtype=jnp.bfloat16),
            )
            j_l0_dec_step = jax.jit(
                lambda p, dc, c, sl: stack_forward(
                    p.levels[0].decoder, cfg.levels[0].decoder, c[:, None, :], cache=dc, cache_pos=4 + sl, pos_offset=4 + sl
                )[0][:, -1, :]
            )
            j_l0_dec_with_lm = jax.jit(
                lambda p, dc, c, sl: project_logits(
                    p,
                    rms_norm(
                        stack_forward(
                            p.levels[0].decoder, cfg.levels[0].decoder, c[:, None, :], cache=dc, cache_pos=4 + sl, pos_offset=4 + sl
                        )[0][:, -1, :],
                        p.final_norm,
                        eps=1e-6,
                    ),
                ).argmax(-1)
            )
            sub4 = jnp.zeros((b, 4, cfg.d_token), dtype=jnp.bfloat16)
            j_l0_enc = jax.jit(
                lambda p, ec, s4, pos: stack_forward(
                    p.levels[0].encoder,
                    cfg.levels[0].encoder,
                    chunker_forward(p.levels[0].chunker, cfg.levels[0], s4, eps=1e-6),
                    cache=ec,
                    cache_pos=pos,
                    pos_offset=pos,
                )[0][:, 0, :]
            )
            j_l1_dec = jax.jit(
                lambda p, dc, c, sl: stack_forward(
                    p.levels[1].decoder, cfg.levels[1].decoder, c[:, None, :], cache=dc, cache_pos=4 + sl, pos_offset=4 + sl
                )[0][:, -1, :]
            )
            j_l1_enc_lat = jax.jit(
                lambda p, ec, s4, pos: stack_forward(
                    p.levels[1].encoder,
                    cfg.levels[1].encoder,
                    chunker_forward(p.levels[1].chunker, cfg.levels[1], s4, eps=1e-6),
                    cache=ec,
                    cache_pos=pos,
                    pos_offset=pos,
                    use_latent_mla=True,
                )[0][:, 0, :]
            )
            j_l1_enc_exp = jax.jit(
                lambda p, ec, s4, pos: stack_forward(
                    p.levels[1].encoder,
                    cfg.levels[1].encoder,
                    chunker_forward(p.levels[1].chunker, cfg.levels[1], s4, eps=1e-6),
                    cache=ec,
                    cache_pos=pos,
                    pos_offset=pos,
                    use_latent_mla=False,
                )[0][:, 0, :]
            )

            pos0 = jnp.asarray(p_ctx // 4, dtype=jnp.int32)
            pos1 = jnp.asarray(p_ctx // 16, dtype=jnp.int32)
            slot1 = jnp.asarray(1, dtype=jnp.int32)

            l0_dec_sync_ms = _time_fn(j_l0_dec_step, (params, dec0_empty, x_h, slot1))
            l0_dec_lm_sync_ms = _time_fn(j_l0_dec_with_lm, (params, dec0_empty, x_h, slot1))
            l0_enc_sync_ms = _time_fn(j_l0_enc, (params, c_lat.enc_caches[0], sub4, pos0))
            l1_dec_sync_ms = _time_fn(j_l1_dec, (params, dec1_empty, x_h, slot1))
            l1_enc_lat_sync_ms = _time_fn(j_l1_enc_lat, (params, c_lat.enc_caches[1], sub4, pos1))
            l1_enc_exp_sync_ms = _time_fn(j_l1_enc_exp, (params, c_exp.enc_caches[1], sub4, pos1))

            l0_dec_dev_ms = _time_device_fori(
                lambda sa, c, _i: stack_forward(
                    sa[0].levels[0].decoder,
                    cfg.levels[0].decoder,
                    (sa[2] + c.astype(jnp.bfloat16) * 1e-6)[:, None, :],
                    cache=sa[1],
                    cache_pos=4 + sa[3],
                    pos_offset=4 + sa[3],
                )[0][:, -1, 0].sum().astype(jnp.float32) * 1e-7,
                (params, dec0_empty, x_h, slot1),
                c0,
            )
            l0_enc_dev_ms = _time_device_fori(
                lambda sa, c, _i: stack_forward(
                    sa[0].levels[0].encoder,
                    cfg.levels[0].encoder,
                    chunker_forward(sa[0].levels[0].chunker, cfg.levels[0], sa[2] + c.astype(jnp.bfloat16) * 1e-6, eps=1e-6),
                    cache=sa[1],
                    cache_pos=sa[3],
                    pos_offset=sa[3],
                )[0][:, 0, 0].sum().astype(jnp.float32) * 1e-7,
                (params, c_lat.enc_caches[0], sub4, pos0),
                c0,
            )
            l1_dec_dev_ms = _time_device_fori(
                lambda sa, c, _i: stack_forward(
                    sa[0].levels[1].decoder,
                    cfg.levels[1].decoder,
                    (sa[2] + c.astype(jnp.bfloat16) * 1e-6)[:, None, :],
                    cache=sa[1],
                    cache_pos=4 + sa[3],
                    pos_offset=4 + sa[3],
                )[0][:, -1, 0].sum().astype(jnp.float32) * 1e-7,
                (params, dec1_empty, x_h, slot1),
                c0,
            )
            l1_enc_lat_dev_ms = _time_device_fori(
                lambda sa, c, _i: stack_forward(
                    sa[0].levels[1].encoder,
                    cfg.levels[1].encoder,
                    chunker_forward(sa[0].levels[1].chunker, cfg.levels[1], sa[2] + c.astype(jnp.bfloat16) * 1e-6, eps=1e-6),
                    cache=sa[1],
                    cache_pos=sa[3],
                    pos_offset=sa[3],
                    use_latent_mla=True,
                )[0][:, 0, 0].sum().astype(jnp.float32) * 1e-7,
                (params, c_lat.enc_caches[1], sub4, pos1),
                c0,
            )
            l1_enc_exp_dev_ms = _time_device_fori(
                lambda sa, c, _i: stack_forward(
                    sa[0].levels[1].encoder,
                    cfg.levels[1].encoder,
                    chunker_forward(sa[0].levels[1].chunker, cfg.levels[1], sa[2] + c.astype(jnp.bfloat16) * 1e-6, eps=1e-6),
                    cache=sa[1],
                    cache_pos=sa[3],
                    pos_offset=sa[3],
                    use_latent_mla=False,
                )[0][:, 0, 0].sum().astype(jnp.float32) * 1e-7,
                (params, c_exp.enc_caches[1], sub4, pos1),
                c0,
            )

            amort_sync_ms = (
                l0_dec_sync_ms + lm_sync_ms + (l0_enc_sync_ms / 4.0) + (l1_dec_sync_ms / 4.0) + (l1_enc_lat_sync_ms / 16.0)
            )
            amort_dev_ms = (
                l0_dec_dev_ms + lm_dev_ms + (l0_enc_dev_ms / 4.0) + (l1_dec_dev_ms / 4.0) + (l1_enc_lat_dev_ms / 16.0)
            )
            ctx_rows[f"P{p_ctx}"] = {
                "l0_dec_step_sync_ms": l0_dec_sync_ms,
                "l0_dec_plus_lm_sync_ms": l0_dec_lm_sync_ms,
                "l0_enc_rollover_sync_ms": l0_enc_sync_ms,
                "l1_dec_step_sync_ms": l1_dec_sync_ms,
                "l1_enc_mla_absorbed_sync_ms": l1_enc_lat_sync_ms,
                "l1_enc_mla_expanded_sync_ms": l1_enc_exp_sync_ms,
                "amortized_sync_ms_per_tok": amort_sync_ms,
                "l0_dec_step_device_ms": l0_dec_dev_ms,
                "lm_head_device_ms": lm_dev_ms,
                "l0_enc_rollover_device_ms": l0_enc_dev_ms,
                "l1_dec_step_device_ms": l1_dec_dev_ms,
                "l1_enc_mla_absorbed_device_ms": l1_enc_lat_dev_ms,
                "l1_enc_mla_expanded_device_ms": l1_enc_exp_dev_ms,
                "amortized_device_ms_per_tok": amort_dev_ms,
                "device_l0_dec_pct": 100.0 * l0_dec_dev_ms / amort_dev_ms,
                "device_lm_head_pct": 100.0 * lm_dev_ms / amort_dev_ms,
                "device_l0_enc_amort_pct": 100.0 * (l0_enc_dev_ms / 4.0) / amort_dev_ms,
                "device_l1_dec_amort_pct": 100.0 * (l1_dec_dev_ms / 4.0) / amort_dev_ms,
                "device_l1_mla_amort_pct": 100.0 * (l1_enc_lat_dev_ms / 16.0) / amort_dev_ms,
            }

        results[key] = {
            "lm_head_sync_ms": lm_sync_ms,
            "lm_head_device_ms": lm_dev_ms,
            "moe": moe_comp,
            "contexts": ctx_rows,
        }
        p256 = ctx_rows["P256"]
        print(
            f"[profile_jax B={b:2d}] device_kernel={p256['amortized_device_ms_per_tok']:.3f}ms/tok "
            f"(L0dec={p256['l0_dec_step_device_ms']:.3f}ms[{p256['device_l0_dec_pct']:.1f}%], "
            f"LM={lm_dev_ms:.3f}ms[{p256['device_lm_head_pct']:.1f}%], "
            f"L0enc/4={p256['l0_enc_rollover_device_ms']/4:.3f}ms, "
            f"L1dec/4={p256['l1_dec_step_device_ms']/4:.3f}ms, "
            f"MLA/16={p256['l1_enc_mla_absorbed_device_ms']/16:.3f}ms) | "
            f"MoE L0_dec ragged={moe_comp['L0_dec_E96_K3']['ragged_dot_device_ms']:.3f}ms vs gather={moe_comp['L0_dec_E96_K3']['direct_gather_device_ms']:.3f}ms",
            flush=True,
        )

    _merge_json(out_path, "profile_jax", results)
    print(f"Saved profile_jax results to {out_path}", flush=True)


def _run_jax_chunk_stream_backend(out_path: Path, n_trials: int) -> None:
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from photon_tpu.photon_jp import (
        load_photon_jp_checkpoint,
        photon_jp_hiergen_generate,
    )

    loaded = load_photon_jp_checkpoint(
        PINNED_REPO, revision=PINNED_REV, dtype=jnp.bfloat16, verify_sha256=False, local_files_only=True
    )
    jax.block_until_ready(loaded.params)

    rows = []
    for b, p_len, g_len, cr in CHUNK_STREAM_MATRIX:
        prompt = jnp.asarray(_make_prompt_ids(loaded.tokenizer, b, p_len), dtype=jnp.int32)
        kwargs = dict(
            max_new_tokens=g_len,
            greedy=True,
            eos_token_id=None,
            use_latent_mla=True,
            execution_mode="chunk_stream",
            moe_dispatch="auto",
            prefill_attn="auto",
        )
        t_w0 = time.perf_counter()
        out_w, _ = photon_jp_hiergen_generate(loaded.params, loaded.config, prompt, **kwargs)
        jax.block_until_ready(out_w)
        warmup_s = time.perf_counter() - t_w0

        pres, decs = [], []
        for _ in range(n_trials):
            out, st = photon_jp_hiergen_generate(loaded.params, loaded.config, prompt, **kwargs)
            jax.block_until_ready(out)
            pres.append(st["prefill_s"])
            decs.append(st["decode_s"])
        dec_s = statistics.median(decs)
        pre_s = statistics.median(pres)
        row = {
            "batch_size": b,
            "prompt_len": p_len,
            "gen_len": g_len,
            "crosses_1024": cr,
            "warmup_compile_s": warmup_s,
            "prefill_ms": pre_s * 1000.0,
            "decode_tok_s": (b * g_len) / max(dec_s, 1e-9),
            "per_req_ms_per_tok": 1000.0 * dec_s / max(g_len, 1),
        }
        rows.append(row)
        print(
            f"[jax_chunk_stream] B={b:2d} P={p_len:4d} G={g_len:3d}: "
            f"dec={row['decode_tok_s']:7.1f} tok/s ({row['per_req_ms_per_tok']:6.2f} ms/step) | "
            f"pre={row['prefill_ms']:6.2f}ms",
            flush=True,
        )

    # Interactive EOS comparison on "日本の首都は" (B=1, G=64, eos_token_id=2)
    ja_ids = loaded.tokenizer.encode("日本の首都は", add_special_tokens=False).ids
    ja_prompt = jnp.asarray([ja_ids], dtype=jnp.int32)
    eos_id = loaded.tokenizer.token_to_id("</s>")
    pad_id = loaded.tokenizer.token_to_id("<PAD|LLM-jp>") or 4
    eos_cmp = {}
    for mode, md, pa in (
        ("host_baseline", "ragged_dot", "xla"),
        ("chunk_stream", "auto", "auto"),
        ("device_scan", "auto", "auto"),
    ):
        kw = dict(
            max_new_tokens=64,
            greedy=True,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            use_latent_mla=True,
            execution_mode=mode,
            moe_dispatch=md,
            prefill_attn=pa,
        )
        t_w0 = time.perf_counter()
        out_w, _ = photon_jp_hiergen_generate(loaded.params, loaded.config, ja_prompt, **kw)
        jax.block_until_ready(out_w)
        warmup_s = time.perf_counter() - t_w0
        decs, pres = [], []
        last_n = 0
        for _ in range(n_trials):
            out, st = photon_jp_hiergen_generate(loaded.params, loaded.config, ja_prompt, **kw)
            jax.block_until_ready(out)
            decs.append(st["decode_s"])
            pres.append(st["prefill_s"])
            last_n = int(st["new_tokens"])
        dec_s = statistics.median(decs)
        eos_cmp[mode] = {
            "prompt": "日本の首都は",
            "new_tokens": last_n,
            "warmup_compile_s": warmup_s,
            "prefill_ms": statistics.median(pres) * 1000.0,
            "decode_tok_s": last_n / max(dec_s, 1e-9),
            "ms_per_tok": 1000.0 * dec_s / max(last_n, 1),
        }
        print(
            f"[interactive EOS {mode:13s}] new_toks={last_n} | "
            f"{eos_cmp[mode]['decode_tok_s']:7.1f} tok/s ({eos_cmp[mode]['ms_per_tok']:.2f} ms/tok)",
            flush=True,
        )

    _merge_json(
        out_path,
        "jax_chunk_stream",
        {
            "backend": "jax_chunk_stream",
            "device_name": str(jax.devices()[0]),
            "rows": rows,
            "interactive_eos": eos_cmp,
        },
    )
    print(f"Saved jax_chunk_stream results to {out_path}", flush=True)


def _run_moe_crossover_backend(out_path: Path) -> None:
    import jax
    import jax.numpy as jnp

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from photon_tpu.photon_jp import (
        GPU_MOE_GATHER_MAX_TOKENS,
        load_photon_jp_checkpoint,
    )
    from photon_tpu.photon_jp.moe import moe_forward

    loaded = load_photon_jp_checkpoint(
        PINNED_REPO, revision=PINNED_REV, dtype=jnp.bfloat16, verify_sha256=False, local_files_only=True
    )
    p, cfg = loaded.params, loaded.config

    def _time_fori(moe_p, moe_c, x, mode: str, n_loop: int = 30) -> float:
        @jax.jit
        def _loop(mp, x0):
            def _body(_i, c):
                y = moe_forward(mp, moe_c, x0 + c.astype(jnp.bfloat16) * 1e-6, moe_dispatch=mode)
                return y[:, 0, 0].sum().astype(jnp.float32) * 1e-7
            return jax.lax.fori_loop(0, n_loop, _body, jnp.float32(0.0))

        for _ in range(2):
            jax.block_until_ready(_loop(moe_p, x))
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(_loop(moe_p, x))
            ts.append(((time.perf_counter() - t0) * 1000.0) / n_loop)
        return float(statistics.median(ts))

    layers = [
        ("L0_dec_E96_K3", p.levels[0].decoder.layers[1].ffn, cfg.levels[0].decoder.moe),
        ("L0_enc_E96_K4", p.levels[0].encoder.layers[1].ffn, cfg.levels[0].encoder.moe),
        ("L1_dec_E24_K3", p.levels[1].decoder.layers[1].ffn, cfg.levels[1].decoder.moe),
    ]
    ns = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
    results: dict[str, list[dict[str, Any]]] = {}
    for name, mp, mc in layers:
        layer_rows = []
        for n in ns:
            x = jax.random.normal(jax.random.PRNGKey(n), (n, 1, cfg.d_token), dtype=jnp.bfloat16)
            tg = _time_fori(mp, mc, x, "gather")
            tb = _time_fori(mp, mc, x, "batched")
            tr = _time_fori(mp, mc, x, "ragged_dot")
            best = min((("gather", tg), ("batched", tb), ("ragged_dot", tr)), key=lambda kv: kv[1])[0]
            layer_rows.append(
                {
                    "n_tokens": n,
                    "gather_ms": tg,
                    "batched_ms": tb,
                    "ragged_dot_ms": tr,
                    "best": best,
                }
            )
            print(
                f"[moe_crossover {name}] N={n:4d}: gather={tg:.3f}ms | "
                f"batched={tb:.3f}ms | ragged={tr:.3f}ms | best={best}",
                flush=True,
            )
        results[name] = layer_rows

    _merge_json(
        out_path,
        "moe_crossover",
        {
            "backend": "moe_crossover",
            "device_name": str(jax.devices()[0]),
            "gpu_moe_gather_max_tokens": GPU_MOE_GATHER_MAX_TOKENS,
            "layers": results,
        },
    )
    print(f"Saved moe_crossover results to {out_path}", flush=True)


def _index_rows(section: dict[str, Any] | None, tag: str | None = None) -> dict[tuple[int, int, int], dict[str, Any]]:
    if not section:
        return {}
    buckets = section.get(tag, []) if tag else section.get("native", []) + section.get("extended", [])
    return {
        (int(r["batch_size"]), int(r["prompt_len"]), int(r["gen_len"])): r
        for r in buckets
        if r.get("status") == "ok"
    }


def _infer_tpu_moe_policy(moe_crossover: dict[str, Any]) -> tuple[int, str, str]:
    """Infer recommended GPU/TPU low-N gather threshold and high-N prefill dispatch."""
    if not moe_crossover:
        return 0, "ragged_dot", "No MoE crossover data present."
    # Check low-N (N <= 128) threshold from L0 layers where E=96 makes gather most attractive
    l0_names = [n for n in ("L0_dec_E96_K3", "L0_enc_E96_K4") if n in moe_crossover]
    target_names = l0_names or list(moe_crossover.keys())
    max_gather_n = 0
    for name in target_names:
        rows = sorted(moe_crossover[name], key=lambda r: int(r["n_tokens"]))
        contiguous = 0
        for r in rows:
            n = int(r["n_tokens"])
            if r.get("best") == "gather":
                contiguous = n
            elif n <= 64 and contiguous == 0:
                break
        max_gather_n = max(max_gather_n, contiguous)

    high_wins: dict[str, int] = {"gather": 0, "batched": 0, "ragged_dot": 0}
    for rows in moe_crossover.values():
        for r in rows:
            if int(r["n_tokens"]) >= 512 and r.get("best") in high_wins:
                high_wins[r["best"]] += 1
    prefill_best = max(high_wins.items(), key=lambda kv: kv[1])[0] if any(high_wins.values()) else "ragged_dot"
    note = (
        f"Recommended `TPU_MOE_GATHER_MAX_TOKENS = {max_gather_n}` and "
        f"high-N (`N >= 512`) prefill dispatch = `{prefill_best}` "
        f"(high-N layer wins: {high_wins})."
    )
    return max_gather_n, prefill_best, note


def format_tpu_comparison_markdown(
    gpu_data: dict[str, Any],
    tpu_data: dict[str, Any],
    baseline_data: dict[str, Any] | None = None,
) -> str:
    """Format cross-hardware Study 12 Markdown tables from GPU + Colab TPU JSONs."""
    tpu_dev = str(tpu_data.get("device_name", "TPU"))
    gpu_opt = gpu_data.get("jax_opt") or gpu_data.get("jax") or {}
    gpu_opt_map = _index_rows(gpu_opt)
    pt_map = _index_rows((baseline_data or gpu_data).get("torch_eager"))
    tpu_base = tpu_data.get("baseline")
    tpu_opt = tpu_data.get("optimized")
    tpu_base_map = _index_rows(tpu_base)
    tpu_opt_map = _index_rows(tpu_opt)

    lines: list[str] = [f"## Cross-Hardware Qualification Report (`RTX 5080` vs `{tpu_dev}`)", ""]

    # 1. Permanent Scoreboard
    lines += [
        "### 1. Permanent RTX 5080 vs TPU Scoreboard",
        "",
        "| Workload | PT Eager RTX 5080 | JAX Opt RTX 5080 | TPU Baseline | TPU Opt | TPU Opt / GPU Opt |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    headline_specs = [
        ("`B=1` native decode (`512+512`)", (1, 512, 512), "decode_tok_s", "tok/s"),
        ("`B=16` native decode (`512+512`)", (16, 512, 512), "decode_tok_s", "tok/s"),
        ("`B=32` native decode (`512+512`)", (32, 512, 512), "decode_tok_s", "tok/s"),
        ("`B=16` 8K prompt decode (`8192+128`)", (16, 8192, 128), "decode_tok_s", "tok/s"),
        ("`B=16` 1K prefill (`1024+128`)", (16, 1024, 128), "prefill_ms", "ms"),
    ]
    for title, key, field, unit in headline_specs:
        pt_r = pt_map.get(key)
        g_r = gpu_opt_map.get(key)
        tb_r = tpu_base_map.get(key)
        to_r = tpu_opt_map.get(key)
        pt_s = f"`{pt_r[field]:,.1f} {unit}`" if pt_r else "—"
        g_s = f"**`{g_r[field]:,.2f} {unit}`**" if g_r and unit == "ms" else (f"**`{g_r[field]:,.1f} {unit}`**" if g_r else "—")
        tb_s = (f"`{tb_r[field]:,.2f} {unit}`" if unit == "ms" else f"`{tb_r[field]:,.1f} {unit}`") if tb_r else "—"
        to_s = (f"**`{to_r[field]:,.2f} {unit}`**" if unit == "ms" else f"**`{to_r[field]:,.1f} {unit}`**") if to_r else "—"
        if g_r and to_r and g_r[field] > 0 and to_r[field] > 0:
            ratio = (g_r[field] / to_r[field]) if unit == "ms" else (to_r[field] / g_r[field])
            r_s = f"`{ratio:.2f}×`"
        else:
            r_s = "—"
        lines.append(f"| {title} | {pt_s} | {g_s} | {tb_s} | {to_s} | {r_s} |")
    lines.append("")

    # 2. Full TPU Native & Extended Breakdown
    def _append_tpu_table(heading: str, tag: str, caveat: str | None = None) -> list[str]:
        b_map = _index_rows(tpu_base, tag)
        o_map = _index_rows(tpu_opt, tag)
        all_keys = sorted(set(b_map.keys()) | set(o_map.keys()), key=lambda x: (x[1], x[2], x[0]))
        if not all_keys:
            return []
        out_l = [heading, ""]
        if caveat:
            out_l += [caveat, ""]
        out_l += [
            "| `B` | `P` | `G` | Compile (`s`) | Prefill (`ms`) | TTFT (`ms`) | TPU Base (`tok/s`) | TPU Opt (`tok/s`) | Opt/Base | Step (`ms/tok`) | KV Alloc (`KiB`) | Peak (`MiB`) | Parity vs GPU |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for k in all_keys:
            br = b_map.get(k)
            orr = o_map.get(k)
            ref = orr or br
            assert ref is not None
            b_s = f"`{br['decode_tok_s']:,.1f}`" if br else "—"
            o_s = f"**`{orr['decode_tok_s']:,.1f}`**" if orr else "—"
            sp_s = f"`{orr['decode_tok_s'] / br['decode_tok_s']:.2f}×`" if (br and orr and br["decode_tok_s"] > 0) else "—"
            gr = gpu_opt_map.get(k)
            if gr and ref.get("first_16_generated_ids") and gr.get("first_16_generated_ids"):
                eq = ref["first_16_generated_ids"] == gr["first_16_generated_ids"]
                if eq:
                    par_s = "`16/16`"
                else:
                    n_m = sum(a == b for a, b in zip(ref["first_16_generated_ids"], gr["first_16_generated_ids"]))
                    par_s = f"`{n_m}/16`"
            else:
                par_s = "—"
            peak_v = ref.get("peak_bytes_mib", 0.0)
            out_l.append(
                f"| `{k[0]}` | `{k[1]}` | `{k[2]}` | `{ref['warmup_compile_s']:.2f}` | "
                f"`{ref['prefill_ms']:.2f}` | `{ref['ttft_est_ms']:.2f}` | {b_s} | {o_s} | {sp_s} | "
                f"`{ref['per_req_ms_per_tok']:.2f}` | `{ref['kv_alloc_bytes']/1024:.1f}` | `{peak_v:.1f}` | {par_s} |"
            )
        out_l.append("")
        return out_l

    lines += _append_tpu_table("### 2A. TPU Native Context (`P <= 1024`)", "native")
    lines += _append_tpu_table(
        "### 2B. TPU Extended Context Stress Tests (`P > 1024`)",
        "extended",
        "> **Scope Caveat:** Extended `P > 1024` runs measure runtime and KV-cache scaling only and do not establish long-context language quality.",
    )

    # 3. TPU MoE Crossover Analysis
    moe_co = tpu_data.get("moe_crossover") or {}
    lines += ["### 3. TPU MoE Crossover Analysis (`gather` vs `batched` vs `ragged_dot`)", ""]
    if moe_co:
        _, _, policy_note = _infer_tpu_moe_policy(moe_co)
        lines += [policy_note, ""]
        for lname, rows in moe_co.items():
            lines += [
                f"**`{lname}`**",
                "",
                "| `N` | `gather` (ms) | `batched` (ms) | `ragged_dot` (ms) | Winner |",
                "|---:|---:|---:|---:|---|",
            ]
            for r in sorted(rows, key=lambda x: int(x["n_tokens"])):
                lines.append(
                    f"| `{int(r['n_tokens'])}` | `{r['gather_ms']:.3f}` | `{r['batched_ms']:.3f}` | "
                    f"`{r['ragged_dot_ms']:.3f}` | `{r['best']}` |"
                )
            lines.append("")
    else:
        lines += ["No `moe_crossover` section found in TPU JSON.", ""]

    # 4. Metadata & Parity Summary
    sha = tpu_data.get("safetensors_sha256", "unknown")
    sha_ok = sha == PINNED_SHA256
    par_fix = tpu_data.get("parity_fixtures") or {}
    ce_list = tpu_data.get("heldout_ce") or []
    max_ce_diff = max((float(c["diff"]) for c in ce_list), default=None)
    lines += [
        "### 4. TPU Metadata & Parity Summary",
        "",
        f"- **Device / Backend:** `{tpu_dev}` (`{tpu_data.get('backend', 'tpu')}`, count=`{tpu_data.get('device_count', 1)}`), JAX `{tpu_data.get('jax_version', '?')}`",
        f"- **Pinned Repo Rev:** `{tpu_data.get('repo_rev', 'unrecorded')}` | Checkpoint SHA-256 verified: `{sha_ok}` (`{sha}`)",
        f"- **Load / Weights:** `{float(tpu_data.get('load_s', 0.0)):.2f}s`, resident `{float(tpu_data.get('resident_weight_bytes', 0.0))/(1024**2):.1f} MiB`",
    ]
    for mode_lbl, frows in par_fix.items():
        avg_m = sum(float(x["bf16_ref_match"]) for x in frows) / max(len(frows), 1)
        lines.append(f"- **Fixture Greedy Match (`{mode_lbl}`):** avg `{avg_m:.3f}` across {len(frows)} prompts")
    if max_ce_diff is not None:
        lines.append(f"- **Held-Out Passage CE Max Diff vs PyTorch BF16:** `{max_ce_diff:.4f}` nats across {len(ce_list)} passages")
    lines.append("")
    return "\n".join(lines)


def _merge_tpu_report(
    out_path: Path,
    tpu_json_path: Path,
    *,
    baseline_json_path: Path | None = None,
    write_markdown_path: Path | None = None,
) -> None:
    tpu_data = json.loads(tpu_json_path.read_text())
    _merge_json(out_path, "tpu", tpu_data)
    gpu_data = json.loads(out_path.read_text())
    base_data = None
    if baseline_json_path is not None and baseline_json_path.exists():
        base_data = json.loads(baseline_json_path.read_text())
    else:
        default_base = out_path.parent / "baseline_rtx5080.json"
        if default_base.exists() and default_base != out_path:
            base_data = json.loads(default_base.read_text())
    md = format_tpu_comparison_markdown(gpu_data, tpu_data, base_data)
    if write_markdown_path is not None:
        write_markdown_path.parent.mkdir(parents=True, exist_ok=True)
        write_markdown_path.write_text(md, encoding="utf-8")
        print(f"Wrote cross-hardware Markdown report to {write_markdown_path}")
    print(f"Merged TPU results from {tpu_json_path} into {out_path}")
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend",
        choices=[
            "torch_eager",
            "torch_compile",
            "jax",
            "jax_opt",
            "jax_chunk_stream",
            "moe_crossover",
            "profile_jax",
        ],
    )
    parser.add_argument("--scala-ref", default="/tmp/scala_ref")
    parser.add_argument("--out-json", default="checkpoints/photon_jp_250m/baseline_rtx5080.json")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--merge-tpu-json", default=None)
    parser.add_argument("--baseline-json", default=None)
    parser.add_argument("--write-markdown", default=None)
    args = parser.parse_args()

    out_path = Path(args.out_json)
    if args.merge_tpu_json:
        _merge_tpu_report(
            out_path,
            Path(args.merge_tpu_json),
            baseline_json_path=Path(args.baseline_json) if args.baseline_json else None,
            write_markdown_path=Path(args.write_markdown) if args.write_markdown else None,
        )
        if not args.backend:
            return
    if not args.backend:
        parser.error("--backend is required unless --merge-tpu-json is given")

    if args.backend in ("torch_eager", "torch_compile"):
        _run_torch_backend(args.backend, Path(args.scala_ref), out_path, args.trials)
    elif args.backend == "jax":
        _run_jax_backend(
            out_path,
            args.trials,
            backend_key="jax",
            execution_mode="host_baseline",
            moe_dispatch="ragged_dot",
            prefill_attn="xla",
            include_b32=False,
            include_ext_b16=False,
        )
    elif args.backend == "jax_opt":
        _run_jax_backend(
            out_path,
            args.trials,
            backend_key="jax_opt",
            execution_mode="device_scan",
            moe_dispatch="auto",
            prefill_attn="auto",
            include_b32=True,
            include_ext_b16=True,
        )
    elif args.backend == "jax_chunk_stream":
        _run_jax_chunk_stream_backend(out_path, args.trials)
    elif args.backend == "moe_crossover":
        _run_moe_crossover_backend(out_path)
    else:
        _run_profile_jax(out_path)


if __name__ == "__main__":
    main()
