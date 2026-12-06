"""Plot throughput, throughput-per-dollar, context scaling, and KV memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_LABELS = {
    "photon_recgen_parallel": "PHOTON RecGen (Parallel)",
    "photon_recgen_seq": "PHOTON RecGen (Sequential)",
    "photon_hiergen_tf": "PHOTON HierGen (Teacher-Forced)",
    "photon_hiergen": "PHOTON HierGen (Teacher-Forced)",
    "vanilla": "Vanilla Transformer",
}

MODEL_COLORS = {
    "photon_recgen_parallel": "#1b9e77",
    "photon_recgen_seq": "#7570b3",
    "photon_hiergen_tf": "#386cb0",
    "photon_hiergen": "#386cb0",
    "vanilla": "#d95f02",
}


def _is_context_sweep(rows: list[dict]) -> bool:
    batches = {r["batch_size"] for r in rows}
    regimes = list(dict.fromkeys(r["regime"] for r in rows))
    prompt_lens = {r["prompt_len"] for r in rows}
    if len(batches) == 1 and len(prompt_lens) >= 3:
        return True
    if len(batches) == 1 and all(reg.startswith("ctx") for reg in regimes) and len(regimes) >= 2:
        return True
    return False


def _plot_context_scaling(data: dict, rows: list[dict], out_path: Path) -> None:
    batch_size = rows[0]["batch_size"]
    models = list(dict.fromkeys(r["model"] for r in rows))

    fig, (ax_ttft, ax_tot, ax_mem) = plt.subplots(1, 3, figsize=(15, 4.6))

    for m in models:
        m_rows = sorted(
            (r for r in rows if r["model"] == m),
            key=lambda x: x["prompt_len"],
        )
        ctx = [r["prompt_len"] for r in m_rows]
        ttft = [r["ttft_ms"] for r in m_rows]
        tot = [r["total_ms"] for r in m_rows]
        mem_mib = [r["state_bytes_per_sample"] / (1024**2) for r in m_rows]
        label = MODEL_LABELS.get(m, m)
        color = MODEL_COLORS.get(m, None)

        ax_ttft.plot(ctx, ttft, marker="o", label=label, color=color, linewidth=2)
        ax_tot.plot(ctx, tot, marker="s", label=label, color=color, linewidth=2)
        ax_mem.plot(ctx, mem_mib, marker="^", label=label, color=color, linewidth=2)

    ax_ttft.set_title("TTFT vs Context Length")
    ax_ttft.set_xlabel("Prompt Tokens")
    ax_ttft.set_ylabel("TTFT (ms)")
    ax_ttft.grid(True, alpha=0.3)
    ax_ttft.legend(fontsize=8)

    ax_tot.set_title("Total Latency vs Context Length")
    ax_tot.set_xlabel("Prompt Tokens")
    ax_tot.set_ylabel("Total Latency (ms)")
    ax_tot.grid(True, alpha=0.3)

    ax_mem.set_title("Active State Memory / Sample")
    ax_mem.set_xlabel("Prompt Tokens")
    ax_mem.set_ylabel("MiB / sample")
    ax_mem.set_yscale("log")
    ax_mem.grid(True, alpha=0.3, which="both")

    profile = data.get("hardware_profile", {}).get("name", "TPU")
    scale = data.get("scale", "")
    fig.suptitle(
        f"PHOTON vs Vanilla Context Scaling on {profile} (scale={scale}, B={batch_size}, dtype={data.get('dtype')})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_benchmark(data: dict, out_path: Path) -> None:
    rows = [r for r in data["results"] if r.get("status") == "ok"]
    if not rows:
        raise ValueError("No successful benchmark rows found to plot.")

    if _is_context_sweep(rows):
        _plot_context_scaling(data, rows, out_path)
        return

    regimes = list(dict.fromkeys(r["regime"] for r in rows))
    n_regimes = len(regimes)
    fig, axes = plt.subplots(
        n_regimes, 3, figsize=(15, 4.4 * n_regimes), squeeze=False
    )

    for row_idx, regime in enumerate(regimes):
        reg_rows = [r for r in rows if r["regime"] == regime]
        models = list(dict.fromkeys(r["model"] for r in reg_rows))
        p_len = reg_rows[0]["prompt_len"]
        n_tok = reg_rows[0]["new_tokens"]

        ax_thr, ax_usd, ax_mem = axes[row_idx]
        for m in models:
            m_rows = sorted(
                (r for r in reg_rows if r["model"] == m),
                key=lambda x: x["batch_size"],
            )
            bs = [r["batch_size"] for r in m_rows]
            thr = [r["decode_tok_s"] for r in m_rows]
            ktok_usd = [r["tokens_per_dollar"] / 1e3 for r in m_rows]
            mem_mib = [r["state_bytes_per_sample"] / (1024**2) for r in m_rows]
            label = MODEL_LABELS.get(m, m)
            color = MODEL_COLORS.get(m, None)

            ax_thr.plot(bs, thr, marker="o", label=label, color=color, linewidth=2)
            ax_usd.plot(bs, ktok_usd, marker="s", label=label, color=color, linewidth=2)
            ax_mem.plot(bs, mem_mib, marker="^", label=label, color=color, linewidth=2)

        ax_thr.set_title(f"{regime.upper()} ({p_len}+{n_tok}): Decode Throughput")
        ax_thr.set_xlabel("Batch Size")
        ax_thr.set_ylabel("Decode tok/s")
        ax_thr.grid(True, alpha=0.3)
        ax_thr.legend(fontsize=8)

        ax_usd.set_title(f"{regime.upper()}: Throughput per Dollar")
        ax_usd.set_xlabel("Batch Size")
        ax_usd.set_ylabel("K tokens / USD")
        ax_usd.grid(True, alpha=0.3)

        ax_mem.set_title(f"{regime.upper()}: State Memory / Sample")
        ax_mem.set_xlabel("Batch Size")
        ax_mem.set_ylabel("MiB / sample")
        ax_mem.set_yscale("log")
        ax_mem.grid(True, alpha=0.3, which="both")

    profile = data.get("hardware_profile", {}).get("name", "TPU")
    scale = data.get("scale", "")
    fig.suptitle(
        f"PHOTON vs Vanilla Transformer on {profile} (scale={scale}, dtype={data.get('dtype')})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PHOTON TPU benchmark results")
    parser.add_argument("input_json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.input_json.read_text())
    plot_benchmark(data, args.out)
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()
