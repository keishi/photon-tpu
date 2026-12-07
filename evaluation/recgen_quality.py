"""Autonomous RecGen generation metrics, speed/memory eval, and M1 comparison table."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    hierarchical_prefill,
    init_photon_params,
    init_vanilla_params,
    memory_report,
    photon_decode,
    photon_generate,
    vanilla_decode_scan,
    vanilla_generate,
    vanilla_prefill,
)
from training.checkpoint import find_latest_checkpoint, load_checkpoint
from training.data import TokenDataset, load_tokenizer
from training.train import build_model_config

from .perplexity import eval_recgen_conditioned_ppl, eval_standard_ppl

DEFAULT_PROMPTS = [
    "Once upon a time, a little rabbit named Pip found a shiny red key",
    "One sunny morning, Maya and her dog walked into the quiet forest and",
    "Tom wanted to build the tallest tower out of wooden blocks, so he",
    "Deep under the blue sea lived a tiny silver fish who loved to",
]


def ngram_repetition_rate(token_seqs: list[list[int]], n: int = 4) -> float:
    """Fraction of all generated n-grams that are duplicates across samples."""
    total = 0
    unique = 0
    for seq in token_seqs:
        if len(seq) < n:
            continue
        grams = [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]
        total += len(grams)
        unique += len(set(grams))
    if total == 0:
        return 0.0
    return 1.0 - (unique / float(total))


def distinct_ngram_ratio(token_seqs: list[list[int]], n: int = 2) -> float:
    """Ratio of unique n-grams to total generated n-grams (higher = more diverse)."""
    total = 0
    unique_set: set[tuple[int, ...]] = set()
    for seq in token_seqs:
        if len(seq) < n:
            continue
        grams = [tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)]
        total += len(grams)
        unique_set.update(grams)
    if total == 0:
        return 0.0
    return len(unique_set) / float(total)


def generate_samples(
    params,
    cfg: PhotonConfig | VanillaConfig,
    variant: str,
    tokenizer,
    prompts: list[str] | None = None,
    *,
    max_new_tokens: int = 192,
    mode: str = "recgen_parallel",
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int = 0,
    attn_backend: str = "auto",
) -> list[dict]:
    """Generate autonomous continuations and return decoded text + repetition stats."""
    prompts = prompts or DEFAULT_PROMPTS
    do_sample = temperature > 0.0
    # Meta-chunk folded recgen_parallel supports greedy decoding; use sequential for sampling
    use_parallel = mode == "recgen_parallel" and not do_sample

    samples = []
    for i, prompt in enumerate(prompts):
        ids = tokenizer.encode(prompt).ids
        if not ids:
            ids = [0]
        inp = jnp.asarray([ids], dtype=jnp.int32)
        rng_k = jax.random.PRNGKey(seed + i) if do_sample else None

        if variant == "vanilla":
            out_ids = vanilla_generate(
                params,
                cfg,
                inp,
                max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_k=top_k,
                rng_key=rng_k,
                attn_backend=attn_backend,
            )
        else:
            ph_mode = "hiergen_teacher_forced" if mode == "hiergen_tf" else "recgen"
            out_ids = photon_generate(
                params,
                cfg,
                inp,
                max_new_tokens,
                mode=ph_mode,
                parallel_chunks=use_parallel,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_k=top_k,
                rng_key=rng_k,
                attn_backend=attn_backend,
            )
        gen_tokens = [int(t) for t in out_ids[0, len(ids) :].tolist()]
        full_tokens = [int(t) for t in out_ids[0].tolist()]
        samples.append(
            {
                "prompt": prompt,
                "completion": tokenizer.decode(gen_tokens),
                "full_text": tokenizer.decode(full_tokens),
                "gen_tokens": gen_tokens,
                "rep_4gram": ngram_repetition_rate([gen_tokens], n=4),
                "distinct_2gram": distinct_ngram_ratio([gen_tokens], n=2),
            }
        )
    return samples


def measure_autonomous_inference(
    params,
    cfg: PhotonConfig | VanillaConfig,
    variant: str,
    *,
    prompt_len: int = 64,
    new_tokens: int = 256,
    batch_size: int = 16,
    warmup: int = 2,
    iters: int = 3,
    attn_backend: str = "auto",
    parallel_chunks: bool = True,
) -> dict[str, float]:
    """Measure steady-state autonomous decode throughput and persistent KV/state memory."""
    ids = jax.random.randint(
        jax.random.PRNGKey(77), (batch_size, prompt_len), 0, cfg.vocab_size, dtype=jnp.int32
    )

    if variant == "vanilla":
        assert isinstance(cfg, VanillaConfig)

        @jax.jit
        def jit_prefill(p, x):
            return vanilla_prefill(p, cfg, x, new_tokens, attn_backend=attn_backend)

        @jax.jit(donate_argnums=(2,))
        def jit_decode(p, logits, c):
            return vanilla_decode_scan(p, cfg, logits, c, new_tokens)

        for _ in range(warmup):
            lg, c = jit_prefill(params, ids)
            jax.block_until_ready((lg, c))
            t, fc = jit_decode(params, lg, c)
            jax.block_until_ready((t, fc))
            del lg, c, t, fc

        lg, c = jit_prefill(params, ids)
        jax.block_until_ready((lg, c))
        del lg, c

        pf_times, de_times = [], []
        mem = None
        for it in range(iters):
            t0 = time.perf_counter()
            lg, c = jit_prefill(params, ids)
            jax.block_until_ready((lg, c))
            pf_times.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            t, fc = jit_decode(params, lg, c)
            jax.block_until_ready((t, fc))
            de_times.append(time.perf_counter() - t1)
            if it == iters - 1:
                mem = memory_report(fc)
            del lg, c, t, fc
    else:
        assert isinstance(cfg, PhotonConfig)

        @jax.jit
        def jit_prefill(p, x):
            return hierarchical_prefill(
                p, cfg, x, new_tokens, mode="recgen", attn_backend=attn_backend
            )

        @jax.jit(donate_argnums=(1,))
        def jit_decode(p, c):
            return photon_decode(
                p,
                cfg,
                c,
                prompt_len,
                new_tokens,
                parallel_chunks=parallel_chunks,
                rebuild_final_dec_kv=True,
            )

        for _ in range(warmup):
            c = jit_prefill(params, ids)
            jax.block_until_ready(c)
            t, fc = jit_decode(params, c)
            jax.block_until_ready((t, fc))
            del c, t, fc

        c = jit_prefill(params, ids)
        jax.block_until_ready(c)
        del c

        pf_times, de_times = [], []
        mem = None
        for it in range(iters):
            t0 = time.perf_counter()
            c = jit_prefill(params, ids)
            jax.block_until_ready(c)
            pf_times.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            t, fc = jit_decode(params, c)
            jax.block_until_ready((t, fc))
            de_times.append(time.perf_counter() - t1)
            if it == iters - 1:
                mem = memory_report(fc)
            del c, t, fc

    assert mem is not None
    pf_s = sorted(pf_times)[len(pf_times) // 2]
    de_s = sorted(de_times)[len(de_times) // 2]
    return {
        "ttft_ms": pf_s * 1000.0,
        "autonomous_decode_tok_s": (batch_size * new_tokens) / max(de_s, 1e-12),
        "state_bytes_per_sample": float(mem["state_bytes_per_sample"]),
        "state_mib_per_sample": float(mem["state_bytes_per_sample"]) / (1024**2),
        "growing_mib_per_sample": float(mem["growing_bytes"]) / (batch_size * (1024**2)),
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "new_tokens": new_tokens,
    }


def evaluate_run(
    run_dir: Path | str,
    data_dir: Path | str,
    *,
    prefix_len: int = 64,
    eval_batches: int = 32,
    eval_batch_size: int = 16,
    gen_prompts: list[str] | None = None,
    gen_max_tokens: int = 192,
    infer_batch_size: int = 16,
    infer_prompt_len: int = 64,
    infer_new_tokens: int = 256,
    dtype: str = "bfloat16",
    attn_backend: str = "auto",
) -> dict:
    """Load latest checkpoint + summary and produce complete M1 evaluation report."""
    run_dir = Path(run_dir)
    data_dir = Path(data_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    variant = summary["variant"]
    scale = summary["scale"]
    vocab_size = int(summary["vocab_size"])
    seq_len = int(summary["seq_len"])

    ckpt_path = find_latest_checkpoint(run_dir)
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found under {run_dir / 'checkpoints'}")
    converter_alignment = summary.get("converter_alignment")
    if converter_alignment is None:
        meta_path = ckpt_path / "meta.json"
        if meta_path.exists():
            converter_alignment = (
                json.loads(meta_path.read_text())
                .get("config", {})
                .get("converter_alignment")
            )
    if converter_alignment is None:
        converter_alignment = "previous_parent"

    cfg = build_model_config(
        variant,
        scale,
        vocab_size=vocab_size,
        converter_alignment=converter_alignment,
    )
    eval_dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    if variant == "vanilla":
        tpl = init_vanilla_params(jax.random.PRNGKey(0), cfg, dtype=eval_dtype)
    else:
        tpl = init_photon_params(jax.random.PRNGKey(0), cfg, dtype=eval_dtype)

    params = load_checkpoint(ckpt_path, tpl)["params"]

    val_ds = TokenDataset(data_dir / "val.bin", seq_len=seq_len, seed=1338)
    std_ppl = eval_standard_ppl(
        params,
        cfg,
        variant,
        val_ds,
        batch_size=eval_batch_size,
        max_batches=eval_batches,
        prefix_len=prefix_len,
        attn_backend=attn_backend,
    )

    rec_ppl = None
    if variant != "vanilla" and getattr(cfg, "num_levels", 1) >= 2:
        assert isinstance(cfg, PhotonConfig)
        rec_ppl = eval_recgen_conditioned_ppl(
            params,
            cfg,
            val_ds,
            batch_size=eval_batch_size,
            max_batches=eval_batches,
            prefix_len=prefix_len,
            attn_backend=attn_backend,
        )

    tokenizer = load_tokenizer(data_dir / "tokenizer.json")
    samples = generate_samples(
        params,
        cfg,
        variant,
        tokenizer,
        gen_prompts,
        max_new_tokens=gen_max_tokens,
        mode="recgen_parallel" if variant != "vanilla" else "vanilla",
        temperature=0.0,
        attn_backend=attn_backend,
    )
    greedy_rep = ngram_repetition_rate([s["gen_tokens"] for s in samples], n=4)
    greedy_div = distinct_ngram_ratio([s["gen_tokens"] for s in samples], n=2)

    infer = measure_autonomous_inference(
        params,
        cfg,
        variant,
        prompt_len=infer_prompt_len,
        new_tokens=infer_new_tokens,
        batch_size=infer_batch_size,
        attn_backend=attn_backend,
    )

    report = {
        "variant": variant,
        "scale": scale,
        "converter_alignment": getattr(cfg, "converter_alignment", None),
        "param_count": summary["param_count"],
        "tokens_seen": summary["tokens_seen"],
        "train_tok_s": summary["train_tok_s"],
        "total_train_flops": summary["total_train_flops"],
        "wall_s": summary["wall_s"],
        **std_ppl,
        **(
            rec_ppl
            if rec_ppl is not None
            else {"recgen_cond_nll": None, "recgen_cond_ppl": None}
        ),
        "repetition_rate_4gram": greedy_rep,
        "distinct_2gram": greedy_div,
        "inference": infer,
        "samples": [
            {k: v for k, v in s.items() if k != "gen_tokens"} for s in samples
        ],
        "checkpoint": ckpt_path.name,
    }
    (run_dir / "eval_report.json").write_text(json.dumps(report, indent=2))
    return report


def format_m1_comparison_table(reports: dict[str, dict]) -> str:
    """Format the 7-row M1 comparison table across Vanilla and PHOTON-A/B/C."""
    order = ["vanilla", "photon_a", "photon_b", "photon_c"]
    labels = {
        "vanilla": "Vanilla",
        "photon_a": "PHOTON-A",
        "photon_b": "PHOTON-B",
        "photon_c": "PHOTON-C",
    }
    cols = [k for k in order if k in reports]
    header = "| Metric | " + " | ".join(labels[c] for c in cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(cols)) + "|"

    def _row(title: str, fn) -> str:
        return "| " + title + " | " + " | ".join(fn(reports[c]) for c in cols) + " |"

    lines = [
        header,
        sep,
        _row(
            "Validation PPL (standard forward, full / cont)",
            lambda r: f"{r['val_ppl']:.2f} / {r['val_ppl_cont']:.2f}",
        ),
        _row(
            "RecGen-conditioned PPL",
            lambda r: "N/A"
            if r.get("recgen_cond_ppl") is None
            else f"{r['recgen_cond_ppl']:.2f}",
        ),
        _row("Training tokens/sec", lambda r: f"{r['train_tok_s']:,.0f}"),
        _row("Training FLOPs", lambda r: f"{r['total_train_flops']:.2e}"),
        _row(
            "Autonomous decode tokens/sec",
            lambda r: f"{r['inference']['autonomous_decode_tok_s']:,.1f}",
        ),
        _row("Repetition rate (4-gram)", lambda r: f"{r['repetition_rate_4gram']*100:.2f}%"),
        _row(
            "Persistent inference memory (MiB/sample)",
            lambda r: f"{r['inference']['state_mib_per_sample']:.3f}",
        ),
    ]
    return "\n".join(lines)
