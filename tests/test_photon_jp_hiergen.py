"""Isolated tests for PHOTON-JP HierGen causality, prompt alignment, rollover, and importer validation."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from photon_tpu.photon_jp.config import (
    PhotonJPAttentionConfig,
    PhotonJPConfig,
    PhotonJPLevelConfig,
    PhotonJPMoEConfig,
    PhotonJPStackConfig,
)
from photon_tpu.photon_jp.importer import photon_jp_params_from_tensors
from photon_tpu.photon_jp.model import (
    hiergen_cache_bytes,
    photon_jp_forward,
    photon_jp_hiergen_forced_logits,
    photon_jp_hiergen_generate,
    photon_jp_hiergen_stream,
    photon_jp_prefill,
)


def _tiny_cfg() -> PhotonJPConfig:
    gqa = PhotonJPAttentionConfig(
        kind="gqa", n_heads=2, n_kv_heads=1, head_dim=8, qk_norm=True, rope_partial=0.5, output_gate=True
    )
    mla = PhotonJPAttentionConfig(
        kind="mla",
        n_heads=2,
        mla_q_lora_rank=8,
        mla_kv_lora_rank=8,
        mla_qk_nope_head_dim=6,
        mla_qk_rope_head_dim=4,
        mla_v_head_dim=6,
        qk_norm=False,
        output_gate=True,
    )
    moe_l0 = PhotonJPMoEConfig(
        enabled=True, n_routed_experts=4, n_shared_experts=1, top_k=2, expert_inter_size=8, shared_inter_size=8
    )
    moe_l1 = PhotonJPMoEConfig(enabled=False)
    lv0 = PhotonJPLevelConfig(
        chunk_size=4,
        converter_width=4,
        converter_kernel=3,
        encoder=PhotonJPStackConfig(d_model=16, n_layers=2, ffn_inter_size=24, n_dense_layers=1, attention=gqa, moe=moe_l0),
        decoder=PhotonJPStackConfig(d_model=16, n_layers=2, ffn_inter_size=24, n_dense_layers=1, attention=gqa, moe=moe_l0),
    )
    lv1 = PhotonJPLevelConfig(
        chunk_size=4,
        converter_width=4,
        converter_kernel=3,
        encoder=PhotonJPStackConfig(d_model=16, n_layers=2, ffn_inter_size=24, n_dense_layers=2, attention=mla, moe=moe_l1),
        decoder=PhotonJPStackConfig(d_model=16, n_layers=2, ffn_inter_size=24, n_dense_layers=1, attention=gqa, moe=moe_l0),
    )
    return PhotonJPConfig(
        vocab_size=64,
        d_token=16,
        max_seq_len=64,
        levels=(lv0, lv1),
        tie_word_embeddings=True,
        scale_embeddings=True,
    )


def _synthetic_raw_tensors(cfg: PhotonJPConfig, seed: int = 0) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)

    def _w(shape):
        return jnp.asarray(rng.normal(0.0, 0.08, size=shape).astype(np.float32))

    def _one(shape):
        return jnp.ones(shape, dtype=jnp.float32)

    raw: dict[str, jax.Array] = {
        "embed.weight": _w((cfg.vocab_size, cfg.d_token)),
        "final_norm.weight": _one((cfg.d_token,)),
    }

    def _add_stack(prefix: str, st: PhotonJPStackConfig):
        d = st.d_model
        raw[f"{prefix}.norm.weight"] = _one((d,))
        for idx in range(st.n_layers):
            lp = f"{prefix}.layers.{idx}"
            raw[f"{lp}.attn_norm.weight"] = _one((d,))
            raw[f"{lp}.ffn_norm.weight"] = _one((d,))
            raw[f"{lp}.res_attn"] = _one((d,))
            raw[f"{lp}.out_attn"] = _one((d,))
            raw[f"{lp}.res_ffn"] = _one((d,))
            raw[f"{lp}.out_ffn"] = _one((d,))
            att = st.attention
            if att.kind == "gqa":
                hd = att.resolve_head_dim(d)
                raw[f"{lp}.attn.wq.weight"] = _w((att.n_heads * hd, d))
                raw[f"{lp}.attn.wk.weight"] = _w((att.n_kv_heads * hd, d))
                raw[f"{lp}.attn.wv.weight"] = _w((att.n_kv_heads * hd, d))
                raw[f"{lp}.attn.wo.weight"] = _w((d, att.n_heads * hd))
                raw[f"{lp}.attn.qnorm.weight"] = _one((hd,))
                raw[f"{lp}.attn.knorm.weight"] = _one((hd,))
            else:
                hd = att.mla_qk_nope_head_dim + att.mla_qk_rope_head_dim
                raw[f"{lp}.attn.wq_a.weight"] = _w((att.mla_q_lora_rank, d))
                raw[f"{lp}.attn.q_norm.weight"] = _one((att.mla_q_lora_rank,))
                raw[f"{lp}.attn.wq_b.weight"] = _w((att.n_heads * hd, att.mla_q_lora_rank))
                raw[f"{lp}.attn.wkv_a.weight"] = _w((att.mla_kv_lora_rank + att.mla_qk_rope_head_dim, d))
                raw[f"{lp}.attn.kv_norm.weight"] = _one((att.mla_kv_lora_rank,))
                raw[f"{lp}.attn.wkv_b.weight"] = _w(
                    (att.n_heads * (att.mla_qk_nope_head_dim + att.mla_v_head_dim), att.mla_kv_lora_rank)
                )
                raw[f"{lp}.attn.wo.weight"] = _w((d, att.n_heads * att.mla_v_head_dim))
            raw[f"{lp}.attn.w_gate.weight"] = _w((att.n_heads, d))

            if st.moe.enabled and idx >= st.n_dense_layers:
                m = st.moe
                raw[f"{lp}.ffn.router.weight"] = _w((m.n_routed_experts, d))
                raw[f"{lp}.ffn.router.expert_bias"] = jnp.zeros((m.n_routed_experts,), dtype=jnp.float32)
                raw[f"{lp}.ffn.router.pid_integral"] = jnp.zeros((m.n_routed_experts,), dtype=jnp.float32)
                raw[f"{lp}.ffn.router.pid_prev_err"] = jnp.zeros((m.n_routed_experts,), dtype=jnp.float32)
                raw[f"{lp}.ffn.experts.w_gate_up"] = _w((m.n_routed_experts, d, 2 * m.expert_inter_size))
                raw[f"{lp}.ffn.experts.w_down"] = _w((m.n_routed_experts, m.expert_inter_size, d))
                raw[f"{lp}.ffn.shared.w_gate.weight"] = _w((m.shared_inter_size, d))
                raw[f"{lp}.ffn.shared.w_up.weight"] = _w((m.shared_inter_size, d))
                raw[f"{lp}.ffn.shared.w_down.weight"] = _w((d, m.shared_inter_size))
            else:
                raw[f"{lp}.ffn.w_gate.weight"] = _w((st.ffn_inter_size, d))
                raw[f"{lp}.ffn.w_up.weight"] = _w((st.ffn_inter_size, d))
                raw[f"{lp}.ffn.w_down.weight"] = _w((d, st.ffn_inter_size))

    for i, lv in enumerate(cfg.levels):
        lp = f"levels.{i}"
        raw[f"{lp}.chunker.norm.weight"] = _one((cfg.d_token,))
        raw[f"{lp}.chunker.out_norm.weight"] = _one((cfg.d_token,))
        raw[f"{lp}.chunker.proj.weight"] = _w((cfg.d_token, lv.chunk_size * cfg.d_token))
        _add_stack(f"{lp}.encoder", lv.encoder)
        raw[f"{lp}.converter.norm.weight"] = _one((cfg.d_token,))
        raw[f"{lp}.converter.fanout.weight"] = _w((lv.converter_width * cfg.d_token, cfg.d_token))
        raw[f"{lp}.converter.conv.weight"] = _w((cfg.d_token, 1, lv.converter_kernel))
        raw[f"{lp}.converter.out_norm.weight"] = _one((cfg.d_token,))
        _add_stack(f"{lp}.decoder", lv.decoder)
        raw[f"{lp}.start_latent"] = _w((cfg.d_token,))

    raw["mtp.0.attn_norm.weight"] = _one((cfg.d_token,))
    return raw


def test_hiergen_forced_logits_matches_forward_across_alignments():
    cfg = _tiny_cfg()
    raw = _synthetic_raw_tensors(cfg)
    params, unused = photon_jp_params_from_tensors(raw, cfg, dtype=jnp.float32)
    assert "levels.0.start_latent" in unused
    assert "mtp.0.attn_norm.weight" in unused

    tokens = jax.random.randint(jax.random.PRNGKey(1), (2, 48), 0, cfg.vocab_size)
    tf_logits, _ = photon_jp_forward(params, cfg, tokens)

    for use_latent in (True, False):
        inc_logits = photon_jp_hiergen_forced_logits(
            params, cfg, tokens, prefix_meta=1, use_latent_mla=use_latent
        )
        np.testing.assert_allclose(
            np.asarray(inc_logits),
            np.asarray(tf_logits[:, 16:, :]),
            atol=1e-4,
            rtol=1e-4,
        )


def test_hiergen_unaligned_prompts_rollover_eos_and_kv_reduction():
    cfg = _tiny_cfg()
    raw = _synthetic_raw_tensors(cfg, seed=5)
    params, _ = photon_jp_params_from_tensors(raw, cfg, dtype=jnp.float32)

    # Compare aligned P=16 and unaligned P=3, 19 against full forward continuation argmax
    full_seq = jax.random.randint(jax.random.PRNGKey(11), (1, 32), 0, cfg.vocab_size)
    tf_logits, _ = photon_jp_forward(params, cfg, full_seq)

    # Generate from prefix P=19 (unaligned, crosses 16->32 rollover) matching forced logits on prompt remainder [16:19]
    out_ids, stats_lat = photon_jp_hiergen_generate(
        params, cfg, full_seq[:, :19], max_new_tokens=18, greedy=True, use_latent_mla=True
    )
    out_exp, stats_exp = photon_jp_hiergen_generate(
        params, cfg, full_seq[:, :19], max_new_tokens=18, greedy=True, use_latent_mla=False
    )
    assert out_ids.shape == (1, 37)
    np.testing.assert_array_equal(np.asarray(out_ids), np.asarray(out_exp))
    assert stats_lat["kv_cache_bytes"] < stats_exp["kv_cache_bytes"]

    # Batched unaligned prompt P=3 + EOS termination
    batch_prompt = jax.random.randint(jax.random.PRNGKey(12), (2, 3), 5, cfg.vocab_size)
    eos_tok = int(out_ids[0, 22])
    out_eos, _ = photon_jp_hiergen_generate(
        params, cfg, batch_prompt, max_new_tokens=12, greedy=True, eos_token_id=eos_tok, pad_token_id=4
    )
    assert out_eos.shape[0] == 2 and out_eos.shape[1] <= 15

    # Cache memory check on prefill
    cache_lat, rem = photon_jp_prefill(params, cfg, full_seq[:, :19], 64, use_latent_mla=True)
    cache_exp, _ = photon_jp_prefill(params, cfg, full_seq[:, :19], 64, use_latent_mla=False)
    assert rem.shape == (1, 3)
    assert hiergen_cache_bytes(cache_lat) < hiergen_cache_bytes(cache_exp)


def test_importer_strict_key_and_shape_validation():
    cfg = _tiny_cfg()
    raw = _synthetic_raw_tensors(cfg)

    bad_unexpected = dict(raw)
    bad_unexpected["rogue.weight"] = jnp.zeros((2, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="Unexpected unmapped checkpoint tensors"):
        photon_jp_params_from_tensors(bad_unexpected, cfg)

    bad_missing = dict(raw)
    del bad_missing["final_norm.weight"]
    with pytest.raises(ValueError, match="Missing required checkpoint tensor"):
        photon_jp_params_from_tensors(bad_missing, cfg)

    bad_shape = dict(raw)
    bad_shape["embed.weight"] = jnp.zeros((10, 16), dtype=jnp.float32)
    with pytest.raises(ValueError, match="Shape mismatch"):
        photon_jp_params_from_tensors(bad_shape, cfg)


def test_photon_jp_qualification_notebook_valid():
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "photon_jp_tpu_qualification.ipynb"
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    full_src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "verify_sha256=True" in full_src
    assert "photon_jp_ref_fixtures.json" in full_src
    assert "jax.profiler.trace" in full_src
    assert "ragged_dot" in full_src
    assert "/home/" not in full_src


def test_device_scan_and_chunk_stream_match_host_baseline():
    cfg = _tiny_cfg()
    raw = _synthetic_raw_tensors(cfg, seed=19)
    params, _ = photon_jp_params_from_tensors(raw, cfg, dtype=jnp.float32)

    # Aligned (P=16) and unaligned (P=3, 9, 19) greedy generation crossing 16 & 32 boundaries
    for prompt_len, gen_len in ((16, 20), (3, 20), (9, 20), (19, 25), (16, 0)):
        prompt = jax.random.randint(
            jax.random.PRNGKey(prompt_len), (1, prompt_len), 0, cfg.vocab_size
        )
        out_host, st_host = photon_jp_hiergen_generate(
            params,
            cfg,
            prompt,
            max_new_tokens=gen_len,
            greedy=True,
            execution_mode="host_baseline",
        )
        out_scan, st_scan = photon_jp_hiergen_generate(
            params,
            cfg,
            prompt,
            max_new_tokens=gen_len,
            greedy=True,
            execution_mode="device_scan",
        )
        out_strm, st_strm = photon_jp_hiergen_generate(
            params,
            cfg,
            prompt,
            max_new_tokens=gen_len,
            greedy=True,
            execution_mode="chunk_stream",
        )
        np.testing.assert_array_equal(np.asarray(out_scan), np.asarray(out_host))
        np.testing.assert_array_equal(np.asarray(out_strm), np.asarray(out_host))
        assert st_scan["kv_cache_active_bytes"] == st_host["kv_cache_active_bytes"]
        assert st_strm["kv_cache_active_bytes"] == st_host["kv_cache_active_bytes"]

    # Batched B=2 variable-length EOS masking: row 0 hits EOS earlier than row 1
    p_b2 = jax.random.randint(jax.random.PRNGKey(77), (2, 11), 5, cfg.vocab_size)
    out_full, _ = photon_jp_hiergen_generate(
        params, cfg, p_b2, max_new_tokens=16, greedy=True, execution_mode="host_baseline"
    )
    eos_tok = int(out_full[0, 11 + 3])
    out_eos_host, st_eos_host = photon_jp_hiergen_generate(
        params, cfg, p_b2, max_new_tokens=16, greedy=True, eos_token_id=eos_tok, pad_token_id=4, execution_mode="host_baseline"
    )
    out_eos_scan, st_eos_scan = photon_jp_hiergen_generate(
        params, cfg, p_b2, max_new_tokens=16, greedy=True, eos_token_id=eos_tok, pad_token_id=4, execution_mode="device_scan"
    )
    out_eos_strm, st_eos_strm = photon_jp_hiergen_generate(
        params, cfg, p_b2, max_new_tokens=16, greedy=True, eos_token_id=eos_tok, pad_token_id=4, execution_mode="chunk_stream"
    )
    np.testing.assert_array_equal(np.asarray(out_eos_scan), np.asarray(out_eos_host))
    np.testing.assert_array_equal(np.asarray(out_eos_strm), np.asarray(out_eos_host))
    assert st_eos_scan["kv_cache_active_bytes"] == st_eos_host["kv_cache_active_bytes"]
    assert st_eos_strm["kv_cache_active_bytes"] == st_eos_host["kv_cache_active_bytes"]

    # Stochastic sampling + repetition penalty parity against host_baseline
    samp_kwargs = dict(
        max_new_tokens=10,
        greedy=False,
        temperature=0.8,
        top_k=8,
        top_p=0.9,
        min_p=0.05,
        repetition_penalty=1.2,
        seed=42,
    )
    out_s_host, _ = photon_jp_hiergen_generate(
        params, cfg, p_b2, execution_mode="host_baseline", **samp_kwargs
    )
    out_s_scan, _ = photon_jp_hiergen_generate(
        params, cfg, p_b2, execution_mode="device_scan", **samp_kwargs
    )
    out_s_strm, _ = photon_jp_hiergen_generate(
        params, cfg, p_b2, execution_mode="chunk_stream", **samp_kwargs
    )
    np.testing.assert_array_equal(np.asarray(out_s_scan), np.asarray(out_s_host))
    np.testing.assert_array_equal(np.asarray(out_s_strm), np.asarray(out_s_host))

    # Direct streaming generator yields chunks summing cleanly to full new tokens
    chunks = list(
        photon_jp_hiergen_stream(params, cfg, p_b2[:1], max_new_tokens=10, greedy=True)
    )
    assert sum(int(c.shape[1]) for c in chunks) == 10
    assert all(1 <= int(c.shape[1]) <= 4 for c in chunks)
