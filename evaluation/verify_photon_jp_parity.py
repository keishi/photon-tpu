#!/usr/bin/env python
"""Layer-by-layer FP32 & BF16 numerical parity verification of photon_jp against PyTorch SCALA."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Pin strict IEEE FP32 (no TF32) before compiling any matmuls when running FP32 parity.
jax.config.update("jax_default_matmul_precision", "highest")

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from photon_tpu.photon_jp import (
    PINNED_250M_REPO,
    PINNED_250M_REV,
    load_photon_jp_checkpoint,
    photon_jp_forward,
    photon_jp_hiergen_forced_logits,
    photon_jp_hiergen_generate,
)

HELD_OUT_JA_PASSAGES = [
    (
        "wikipedia_tokyo",
        "東京は日本の首都であり、政治・経済・文化の中心地として世界有数の大都市圏を形成している。"
        "明治維新後に江戸から東京へ改称されて以来、急速な近代化と都市基盤の整備が進み、"
        "鉄道網や金融機関、大学や研究機関が集中する国際都市へと発展した。",
    ),
    (
        "ai_history",
        "深層学習は多層のニューラルネットワークを用いてデータから階層的な表現を自動的に獲得する手法である。"
        "2010年代以降、大規模な計算資源と大量のテキストデータの利用が可能になったことで、"
        "自然言語処理や画像認識、音声合成などの分野で従来の統計的手法を大きく上回る性能が報告されるようになった。",
    ),
    (
        "architecture_photon",
        "階層型自己回帰言語モデルでは、入力トークン列を一定のチャンク単位で圧縮し、"
        "上位レベルで長距離の文脈依存関係をモデル化したうえで、下位レベルの局所デコーダが"
        "高頻度のトークン生成を担う。これにより計算量とキャッシュ容量の双方を削減できる。",
    ),
    (
        "geography_fuji",
        "富士山は静岡県と山梨県にまたがる標高3776メートルの活火山であり、日本最高峰として知られる。"
        "その美しい円錐形の山容は古くから和歌や浮世絵の題材となり、葛飾北斎の富嶽三十六景は"
        "国内外の芸術に大きな影響を与えた。",
    ),
    (
        "hardware_systems",
        "現代の機械学習アクセラレータにおいて、推論速度は算術演算性能だけでなくメモリ帯域幅や"
        "カーネル起動のオーバーヘッドによって強く制約される。特に小バッチの自己回帰デコードでは、"
        "重みとキー・バリューキャッシュの転送量を抑えることが重要な設計課題となる。",
    ),
]


def _err_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    diff = af - bf
    max_abs = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff * diff)))
    denom = float(np.sqrt(np.mean(bf * bf))) + 1e-12
    rel_rms = rms / denom
    return {"max_abs": max_abs, "rms": rms, "rel_rms": rel_rms}


def _logit_metrics(logits_jax: np.ndarray, logits_pt: np.ndarray, target_ids: np.ndarray | None = None) -> dict[str, float]:
    lj = logits_jax.astype(np.float64)
    lp = logits_pt.astype(np.float64)
    err = _err_stats(lj, lp)

    def _log_softmax(x: np.ndarray) -> np.ndarray:
        mx = np.max(x, axis=-1, keepdims=True)
        shifted = x - mx
        lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        return shifted - lse

    log_pj = _log_softmax(lj)
    log_pp = _log_softmax(lp)
    pp = np.exp(log_pp)
    kl = float(np.mean(np.sum(pp * (log_pp - log_pj), axis=-1)))

    top1_agree = float(np.mean(np.argmax(lj, axis=-1) == np.argmax(lp, axis=-1)))
    top5_j = np.argsort(-lj, axis=-1)[..., :5]
    top5_p = np.argsort(-lp, axis=-1)[..., :5]
    flat_j = top5_j.reshape((-1, 5))
    flat_p = top5_p.reshape((-1, 5))
    top5_overlap = float(
        np.mean([len(set(flat_j[i].tolist()) & set(flat_p[i].tolist())) / 5.0 for i in range(len(flat_j))])
    )

    out = {
        **err,
        "kl_pt_to_jax": kl,
        "top1_agree": top1_agree,
        "top5_agree": top5_overlap,
    }
    if target_ids is not None:
        # Next-token shift alignment: logits[:, t] predicts target_ids[:, t] in PHOTON?
        # Careful: in SCALA / PHOTON-JP, h0[:, t] predicts tokens[:, t] using tokens[:, :t]!
        # Wait: let's verify against ScalaForCausalLM._ce: labels=tokens, no shift!
        flat_lpp = log_pp.reshape((-1, lp.shape[-1]))
        flat_lpj = log_pj.reshape((-1, lj.shape[-1]))
        flat_t = target_ids.reshape((-1,))
        ce_pt = float(-np.mean(flat_lpp[np.arange(len(flat_t)), flat_t]))
        ce_jax = float(-np.mean(flat_lpj[np.arange(len(flat_t)), flat_t]))
        out["ce_pt"] = ce_pt
        out["ce_jax"] = ce_jax
        out["ce_abs_diff"] = abs(ce_pt - ce_jax)
    return out


def _load_torch_scala(scala_ref: Path, dtype: torch.dtype):
    sys.path.insert(0, str(scala_ref))
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from scala.infer.generate import GenerationConfig, ScalaGenerator
    from scala.model.config import ScalaConfig
    from scala.model.hierarchy import ScalaForCausalLM
    from scala.model.loading import load_state_dict_compat

    cfg_p = hf_hub_download(PINNED_250M_REPO, "model_config.json", revision=PINNED_250M_REV, local_files_only=True)
    st_p = hf_hub_download(PINNED_250M_REPO, "model.safetensors", revision=PINNED_250M_REV, local_files_only=True)
    cfg = ScalaConfig.load(cfg_p)
    model = ScalaForCausalLM(cfg)
    sd = load_file(st_p)
    load_state_dict_compat(model, sd, extra_optional=("lm_head.weight",), verbose=False)
    model = model.to(device="cpu", dtype=dtype).eval()
    return model, ScalaGenerator, GenerationConfig


def _run_pt_with_hooks(model, tok_t: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
    hooks = []
    cap: dict[str, Any] = {
        "chunker": [],
        "converter": [],
        "routers": {},
        "blocks": {},
    }

    for li, lv in enumerate(model.levels):
        def _ch_hook(_m, _in, out, l_idx=li):
            cap["chunker"].append((l_idx, out.detach().cpu().float().numpy()))
        def _cv_hook(_m, _in, out, l_idx=li):
            cap["converter"].append((l_idx, out.detach().cpu().float().numpy()))
        hooks.append(lv.chunker.register_forward_hook(_ch_hook))
        hooks.append(lv.converter.register_forward_hook(_cv_hook))

        for role, stack in (("enc", lv.encoder), ("dec", lv.decoder)):
            for bi, blk in enumerate(stack.layers):
                def _blk_hook(_m, _in, out, k=f"L{li}.{role}.{bi}"):
                    cap["blocks"][k] = out.detach().cpu().float().numpy()
                hooks.append(blk.register_forward_hook(_blk_hook))
                if blk.is_moe:
                    def _rt_hook(_m, _in, out, k=f"L{li}.{role}.{bi}"):
                        idx, gate, lgt = out
                        cap["routers"][k] = (
                            idx.detach().cpu().numpy(),
                            gate.detach().cpu().float().numpy(),
                            lgt.detach().cpu().float().numpy(),
                        )
                    hooks.append(blk.ffn.router.register_forward_hook(_rt_hook))

    def _fn_hook(_m, _in, out):
        if "final_norm" not in cap:
            cap["final_norm"] = out.detach().cpu().float().numpy()
    hooks.append(model.final_norm.register_forward_hook(_fn_hook))

    with torch.no_grad():
        out = model(tok_t, return_logits=True)
    for h in hooks:
        h.remove()

    cap["enc_states"] = [x.detach().cpu().float().numpy() for x in out.enc_states]
    cap["dec_states"] = [x.detach().cpu().float().numpy() for x in out.dec_states]
    cap["logits"] = out.logits.detach().cpu().float().numpy()
    return out.logits, cap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scala-ref", default="/tmp/scala_ref")
    parser.add_argument("--out-json", default="checkpoints/photon_jp_250m/parity_report.json")
    parser.add_argument("--fixtures-out", default="evaluation/photon_jp_ref_fixtures.json")
    args = parser.parse_args()

    scala_ref = Path(args.scala_ref)
    if not scala_ref.exists():
        raise FileNotFoundError(f"Pinned PyTorch SCALA repo missing at {scala_ref}")

    report: dict[str, Any] = {
        "checkpoint": PINNED_250M_REPO,
        "revision": PINNED_250M_REV,
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(d) for d in jax.devices()],
    }

    # ------------------------------------------------------------------ #
    # 1. FP32 Parity (PyTorch CPU FP32 vs JAX FP32 with matmul=highest)
    # ------------------------------------------------------------------ #
    print("[Parity] Loading FP32 checkpoints (PyTorch CPU & JAX)...", flush=True)
    loaded_f32 = load_photon_jp_checkpoint(
        PINNED_250M_REPO, revision=PINNED_250M_REV, dtype=jnp.float32, verify_sha256=True, local_files_only=True
    )
    pt_f32, ScalaGenerator, GenerationConfig = _load_torch_scala(scala_ref, torch.float32)

    report["import_report"] = {
        "total_tensors": loaded_f32.report.total_checkpoint_tensors,
        "consumed_tensors": loaded_f32.report.consumed_tensors,
        "unused_training_tensors": list(loaded_f32.report.unused_training_tensors),
        "safetensors_sha256": loaded_f32.report.safetensors_sha256,
        "total_params": loaded_f32.report.total_params,
    }

    # Test 32-token Japanese prompt crossing 2 full 16-token boundaries (B=2)
    base_text = HELD_OUT_JA_PASSAGES[0][1] + HELD_OUT_JA_PASSAGES[1][1]
    base_ids = loaded_f32.tokenizer.encode(base_text, add_special_tokens=False).ids
    batch_tokens = np.array([base_ids[:32], base_ids[32:64]], dtype=np.int32)
    pt_tokens = torch.tensor(batch_tokens, dtype=torch.long)

    _, pt_cap = _run_pt_with_hooks(pt_f32, pt_tokens)
    jax_logits_f32, jax_inter_f32 = photon_jp_forward(
        loaded_f32.params, loaded_f32.config, jnp.asarray(batch_tokens), return_intermediates=True
    )

    layer_parity: dict[str, Any] = {
        "embed": _err_stats(np.asarray(jax_inter_f32["embed"]), pt_cap["enc_states"][0]),
        "chunker_L0": _err_stats(np.asarray(jax_inter_f32["chunker_outs"][0]), dict(pt_cap["chunker"])[0]),
        "chunker_L1": _err_stats(np.asarray(jax_inter_f32["chunker_outs"][1]), dict(pt_cap["chunker"])[1]),
        "enc_state_L1": _err_stats(np.asarray(jax_inter_f32["enc_states"][1]), pt_cap["enc_states"][1]),
        "enc_state_L2": _err_stats(np.asarray(jax_inter_f32["enc_states"][2]), pt_cap["enc_states"][2]),
        "converter_L1": _err_stats(np.asarray(jax_inter_f32["converter_outs"][1]), dict(pt_cap["converter"])[1]),
        "converter_L0": _err_stats(np.asarray(jax_inter_f32["converter_outs"][0]), dict(pt_cap["converter"])[0]),
        "dec_state_L1": _err_stats(np.asarray(jax_inter_f32["dec_states"][1]), pt_cap["dec_states"][1]),
        "dec_state_L0": _err_stats(np.asarray(jax_inter_f32["dec_states"][0]), pt_cap["dec_states"][0]),
        "final_norm": _err_stats(np.asarray(jax_inter_f32["final_norm_out"]), pt_cap["final_norm"]),
        "logits": _logit_metrics(np.asarray(jax_logits_f32), pt_cap["logits"], batch_tokens),
        "blocks": {},
        "routers": {},
    }

    for li, role, jax_key in ((0, "enc", "enc_blocks"), (1, "enc", "enc_blocks"), (1, "dec", "dec_blocks"), (0, "dec", "dec_blocks")):
        for bi, binfo in enumerate(jax_inter_f32[jax_key][li]):
            k = f"L{li}.{role}.{bi}"
            layer_parity["blocks"][k] = _err_stats(np.asarray(binfo["block_out"]), pt_cap["blocks"][k])
            if "moe" in binfo:
                pt_idx, pt_gate, pt_lgt = pt_cap["routers"][k]
                j_idx = np.asarray(binfo["moe"]["topk_idx"])
                j_gate = np.asarray(binfo["moe"]["topk_gate"])
                j_lgt = np.asarray(binfo["moe"]["router_logits"])
                layer_parity["routers"][k] = {
                    "router_logits": _err_stats(j_lgt, pt_lgt),
                    "topk_idx_exact_match": float(np.mean(j_idx == pt_idx)),
                    "topk_idx_set_match": float(
                        np.mean([set(j_idx[r].tolist()) == set(pt_idx[r].tolist()) for r in range(len(j_idx))])
                    ),
                    "topk_gate": _err_stats(j_gate, pt_gate),
                }
    report["fp32_layer_parity"] = layer_parity

    # Incremental HierGen forced_logits parity (T=48 aligned & T=37 unaligned)
    inc_parity = {}
    pt_gen_f32 = ScalaGenerator(pt_f32, device="cpu", dtype=torch.float32, speculative=False)
    for tag, t_len in (("T48_aligned", 48), ("T37_unaligned", 37)):
        tok_seq = np.array([base_ids[:t_len]], dtype=np.int32)
        pt_inc = pt_gen_f32.forced_logits(torch.tensor(tok_seq, dtype=torch.long), mode="hiergen", prefix_meta=1)
        pt_inc_np = pt_inc.detach().cpu().float().numpy()
        j_inc_lat = np.asarray(
            photon_jp_hiergen_forced_logits(loaded_f32.params, loaded_f32.config, jnp.asarray(tok_seq), prefix_meta=1, use_latent_mla=True)
        )
        j_inc_exp = np.asarray(
            photon_jp_hiergen_forced_logits(loaded_f32.params, loaded_f32.config, jnp.asarray(tok_seq), prefix_meta=1, use_latent_mla=False)
        )
        tf_logits_full, _ = photon_jp_forward(loaded_f32.params, loaded_f32.config, jnp.asarray(tok_seq))
        tf_slice = np.asarray(tf_logits_full)[:, 16:, :]
        inc_parity[tag] = {
            "jax_latent_vs_pt_hiergen": _logit_metrics(j_inc_lat, pt_inc_np, tok_seq[:, 16:]),
            "jax_expanded_vs_pt_hiergen": _logit_metrics(j_inc_exp, pt_inc_np, tok_seq[:, 16:]),
            "jax_latent_vs_jax_expanded": _err_stats(j_inc_lat, j_inc_exp),
            "jax_latent_vs_jax_forward": _err_stats(j_inc_lat, tf_slice),
        }
    report["fp32_incremental_hiergen_parity"] = inc_parity

    # Greedy generation FP32 parity across aligned, unaligned, and batched Japanese prompts
    prompts_f32 = [
        ("short_unaligned_p3", "日本の首都は", 1),
        ("med_unaligned", "人工知能の歴史において、深層学習の発展は", 1),
        ("aligned_p16", loaded_f32.tokenizer.decode(base_ids[:16], skip_special_tokens=False), 1),
    ]
    greedy_f32_results = []
    for name, txt, bs in prompts_f32:
        pids = loaded_f32.tokenizer.encode(txt, add_special_tokens=False).ids
        if name == "aligned_p16":
            pids = base_ids[:16]
        p_np = np.array([pids] * bs, dtype=np.int32)
        out_pt = pt_gen_f32.generate(
            torch.tensor(p_np, dtype=torch.long),
            GenerationConfig(max_new_tokens=32, greedy=True, mode="hiergen"),
        ).detach().cpu().numpy()
        out_jax_lat, _ = photon_jp_hiergen_generate(
            loaded_f32.params, loaded_f32.config, jnp.asarray(p_np), max_new_tokens=32, greedy=True, use_latent_mla=True
        )
        out_jax_exp, _ = photon_jp_hiergen_generate(
            loaded_f32.params, loaded_f32.config, jnp.asarray(p_np), max_new_tokens=32, greedy=True, use_latent_mla=False
        )
        pt_new = out_pt[:, len(pids):].tolist()[0]
        jl_new = np.asarray(out_jax_lat)[:, len(pids):].tolist()[0]
        je_new = np.asarray(out_jax_exp)[:, len(pids):].tolist()[0]
        greedy_f32_results.append({
            "name": name,
            "prompt": txt,
            "prompt_len": len(pids),
            "prompt_ids": pids,
            "pt_generated_ids": pt_new,
            "jax_latent_generated_ids": jl_new,
            "jax_expanded_generated_ids": je_new,
            "exact_match_latent_vs_pt": pt_new == jl_new,
            "exact_match_expanded_vs_pt": pt_new == je_new,
            "decoded_text": loaded_f32.tokenizer.decode([int(x) for x in out_jax_lat[0]]),
        })

    # Batched B=2 unaligned prompt FP32 greedy parity
    p_b2 = np.array([base_ids[:9], base_ids[20:29]], dtype=np.int32)
    out_pt_b2 = pt_gen_f32.generate(
        torch.tensor(p_b2, dtype=torch.long),
        GenerationConfig(max_new_tokens=32, greedy=True, mode="hiergen"),
    ).detach().cpu().numpy()
    out_jax_b2, _ = photon_jp_hiergen_generate(
        loaded_f32.params, loaded_f32.config, jnp.asarray(p_b2), max_new_tokens=32, greedy=True, use_latent_mla=True
    )
    pt_b2_new = out_pt_b2[:, 9:].tolist()
    j_b2_new = np.asarray(out_jax_b2)[:, 9:].tolist()
    greedy_f32_results.append({
        "name": "batched_b2_p9",
        "prompt": "<batched B=2, P=9>",
        "prompt_len": 9,
        "exact_match_latent_vs_pt": pt_b2_new == j_b2_new,
        "pt_generated_ids": pt_b2_new,
        "jax_latent_generated_ids": j_b2_new,
    })
    report["fp32_greedy_generation"] = greedy_f32_results

    # Held-out 5 Japanese passages FP32
    passages_f32 = []
    for pname, ptxt in HELD_OUT_JA_PASSAGES:
        pids = loaded_f32.tokenizer.encode(ptxt, add_special_tokens=False).ids
        arr = np.array([pids], dtype=np.int32)
        with torch.no_grad():
            pt_out = pt_f32(torch.tensor(arr, dtype=torch.long), return_logits=True)
        j_lgt, _ = photon_jp_forward(loaded_f32.params, loaded_f32.config, jnp.asarray(arr))
        lm = _logit_metrics(np.asarray(j_lgt), pt_out.logits.detach().cpu().float().numpy(), arr)
        chars = len(ptxt)
        lm["tokens"] = len(pids)
        lm["chars"] = chars
        lm["bpc_pt"] = lm["ce_pt"] / math.log(2.0) * (len(pids) / chars)
        lm["bpc_jax"] = lm["ce_jax"] / math.log(2.0) * (len(pids) / chars)
        lm["ppl_pt"] = math.exp(min(lm["ce_pt"], 20.0))
        lm["ppl_jax"] = math.exp(min(lm["ce_jax"], 20.0))
        passages_f32.append({"name": pname, "prompt_ids": pids, **lm})
    report["fp32_heldout_passages"] = passages_f32

    del pt_f32, loaded_f32

    # ------------------------------------------------------------------ #
    # 2. BF16 Parity (RTX 5080 JAX BF16 vs PyTorch BF16)
    # ------------------------------------------------------------------ #
    print("[Parity] Loading BF16 checkpoints (PyTorch CPU & JAX GPU)...", flush=True)
    loaded_bf = load_photon_jp_checkpoint(
        PINNED_250M_REPO, revision=PINNED_250M_REV, dtype=jnp.bfloat16, verify_sha256=False, local_files_only=True
    )
    pt_bf, ScalaGenerator, GenerationConfig = _load_torch_scala(scala_ref, torch.bfloat16)
    pt_gen_bf = ScalaGenerator(pt_bf, device="cpu", dtype=torch.bfloat16, speculative=False)

    passages_bf16 = []
    for pname, ptxt in HELD_OUT_JA_PASSAGES:
        pids = loaded_bf.tokenizer.encode(ptxt, add_special_tokens=False).ids
        arr = np.array([pids], dtype=np.int32)
        with torch.no_grad():
            pt_out = pt_bf(torch.tensor(arr, dtype=torch.long), return_logits=True)
        j_lgt, _ = photon_jp_forward(loaded_bf.params, loaded_bf.config, jnp.asarray(arr))
        lm = _logit_metrics(np.asarray(j_lgt), pt_out.logits.detach().cpu().float().numpy(), arr)
        chars = len(ptxt)
        lm["tokens"] = len(pids)
        lm["chars"] = chars
        lm["bpc_pt"] = lm["ce_pt"] / math.log(2.0) * (len(pids) / chars)
        lm["bpc_jax"] = lm["ce_jax"] / math.log(2.0) * (len(pids) / chars)
        passages_bf16.append({"name": pname, **lm})
    report["bf16_heldout_passages"] = passages_bf16

    greedy_bf16_results = []
    for name, txt, bs in prompts_f32:
        pids = loaded_bf.tokenizer.encode(txt, add_special_tokens=False).ids
        if name == "aligned_p16":
            pids = base_ids[:16]
        p_np = np.array([pids] * bs, dtype=np.int32)
        # Capture logits for divergence margin inspection if needed
        out_pt = pt_gen_bf.generate(
            torch.tensor(p_np, dtype=torch.long),
            GenerationConfig(max_new_tokens=32, greedy=True, mode="hiergen"),
        ).detach().cpu().numpy()
        out_jax, _ = photon_jp_hiergen_generate(
            loaded_bf.params, loaded_bf.config, jnp.asarray(p_np), max_new_tokens=32, greedy=True, use_latent_mla=True
        )
        pt_new = out_pt[:, len(pids):].tolist()[0]
        j_new = np.asarray(out_jax)[:, len(pids):].tolist()[0]
        first_div = next((idx for idx, (a, b) in enumerate(zip(pt_new, j_new)) if a != b), None)
        div_info = None
        if first_div is not None:
            # Measure logit margin at the first diverging step via forward on prefix
            pfx = np.array([pids + pt_new[:first_div]], dtype=np.int32)
            # Reconstruct exact step prediction by forwarding pfx + [0]
            seq_step = np.concatenate([pfx, np.zeros((1, 1), dtype=np.int32)], axis=1)
            with torch.no_grad():
                pl = pt_bf(torch.tensor(seq_step, dtype=torch.long), return_logits=True).logits[0, -1].float().numpy()
            s2 = np.sort(pl)[-2:]
            div_info = {
                "step": first_div,
                "pt_tok": pt_new[first_div],
                "jax_tok": j_new[first_div],
                "pt_top1_top2_margin": float(s2[1] - s2[0]),
            }
        greedy_bf16_results.append({
            "name": name,
            "exact_match": pt_new == j_new,
            "prefix_match_len": first_div if first_div is not None else len(pt_new),
            "token_match_rate": float(np.mean([a == b for a, b in zip(pt_new, j_new)])),
            "first_divergence": div_info,
            "pt_generated_ids": pt_new,
            "jax_generated_ids": j_new,
            "decoded_jax": loaded_bf.tokenizer.decode([int(x) for x in out_jax[0]]),
        })
    report["bf16_greedy_generation"] = greedy_bf16_results

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Write compact tracked reference fixtures (<20 KB) for Colab TPU notebook
    fixtures = {
        "checkpoint": PINNED_250M_REPO,
        "revision": PINNED_250M_REV,
        "safetensors_sha256": loaded_bf.report.safetensors_sha256,
        "greedy_prompts": [
            {
                "name": g["name"],
                "prompt": g["prompt"],
                "prompt_ids": g["prompt_ids"],
                "fp32_expected_ids": g["pt_generated_ids"],
                "bf16_expected_ids": b["jax_generated_ids"],
            }
            for g, b in zip(greedy_f32_results[:3], greedy_bf16_results[:3])
        ],
        "heldout_passages": [
            {
                "name": p["name"],
                "text": t,
                "prompt_ids": p["prompt_ids"],
                "fp32_ce_pt": p["ce_pt"],
                "bf16_ce_pt": pb["ce_pt"],
            }
            for (_, t), p, pb in zip(HELD_OUT_JA_PASSAGES, passages_f32, passages_bf16)
        ],
    }
    Path(args.fixtures_out).write_text(json.dumps(fixtures, indent=2, ensure_ascii=False))

    # Print concise summary
    print("\n=== FP32 LAYER PARITY SUMMARY ===")
    for k in ("embed", "chunker_L0", "chunker_L1", "enc_state_L1", "enc_state_L2", "converter_L1", "converter_L0", "dec_state_L1", "dec_state_L0", "final_norm"):
        s = layer_parity[k]
        print(f"  {k:14s}: max_abs={s['max_abs']:.2e}, rms={s['rms']:.2e}, rel_rms={s['rel_rms']:.2e}")
    ls = layer_parity["logits"]
    print(f"  {'logits':14s}: max_abs={ls['max_abs']:.2e}, rms={ls['rms']:.2e}, kl={ls['kl_pt_to_jax']:.2e}, top1={ls['top1_agree']:.4f}")
    min_router_top1 = min(v["topk_idx_exact_match"] for v in layer_parity["routers"].values())
    max_router_lgt = max(v["router_logits"]["max_abs"] for v in layer_parity["routers"].values())
    print(f"  routers (9 layers): min topk_idx match={min_router_top1:.4f}, max logit diff={max_router_lgt:.2e}")
    for tag, val in inc_parity.items():
        jl = val["jax_latent_vs_pt_hiergen"]
        print(f"  HierGen {tag:14s}: latent_vs_pt max_abs={jl['max_abs']:.2e}, top1={jl['top1_agree']:.4f}, latent_vs_exp_max={val['jax_latent_vs_jax_expanded']['max_abs']:.2e}")
    print("  FP32 greedy exact matches:", [r["exact_match_latent_vs_pt"] for r in greedy_f32_results])
    print("  BF16 held-out mean KL:", np.mean([r["kl_pt_to_jax"] for r in passages_bf16]), "mean top1:", np.mean([r["top1_agree"] for r in passages_bf16]))
    print("  BF16 greedy matches:", [(r["name"], r["exact_match"], r["prefix_match_len"], r["first_divergence"]) for r in greedy_bf16_results])
    print(f"Wrote {out_path} and {args.fixtures_out}")


if __name__ == "__main__":
    main()
