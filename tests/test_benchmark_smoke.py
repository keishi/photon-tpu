"""Smoke test for the benchmark CLI, efficiency metrics, and plotter."""

import json
import subprocess
import sys
from pathlib import Path


def test_benchmark_cli_smoke(tmp_path: Path):
    out_json = tmp_path / "bench.json"
    out_png = tmp_path / "bench.png"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "benchmarks" / "run_benchmark.py"),
        "--scale",
        "tiny",
        "--models",
        "photon_recgen_parallel",
        "photon_recgen_seq",
        "photon_hiergen_tf",
        "vanilla",
        "--regimes",
        "quick",
        "--batch-sizes",
        "2",
        "4",
        "--iters",
        "1",
        "--warmup",
        "1",
        "--dtype",
        "float32",
        "--out",
        str(out_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "photon_recgen_parallel" in proc.stdout
    assert "MXU %" in proc.stdout

    data = json.loads(out_json.read_text())
    assert data["scale"] == "tiny"
    assert data["attn_backend"] == "auto"
    rows = data["results"]
    assert len(rows) == 8  # 4 models x 2 batch sizes

    by_key = {(r["model"], r["batch_size"]): r for r in rows}
    for b in (2, 4):
        p_par = by_key[("photon_recgen_parallel", b)]
        p_hg = by_key[("photon_hiergen_tf", b)]
        v = by_key[("vanilla", b)]
        assert p_par["status"] == "ok"
        assert p_hg["status"] == "ok"
        assert v["status"] == "ok"
        assert "hiergen_teacher_forced" in p_hg["generation_schedule"]
        assert p_par["ttft_ms"] > 0
        assert p_par["total_ms"] > 0
        assert p_par["decode_tok_s"] > 0
        assert p_par["tokens_per_dollar"] > 0
        assert p_par["tpm_state"] > 0
        assert p_par["achieved_tflops"] > 0
        assert p_par["mxu_utilization"] >= 0
        assert "live_hbm_bytes" in p_par
        assert p_par["decode_active_model_bytes"] < p_par["model_bytes"]
        assert p_par["growing_bytes"] < v["growing_bytes"]
        assert p_par["kv_reduction_pct"] > 0

    # Verify --resume skips completed cells without duplicating rows
    proc_resume = subprocess.run(cmd + ["--resume"], capture_output=True, text=True, check=True)
    assert "all cells cached, skipping" in proc_resume.stdout
    data_resumed = json.loads(out_json.read_text())
    assert len(data_resumed["results"]) == 8

    plot_cmd = [
        sys.executable,
        str(repo_root / "benchmarks" / "plot_results.py"),
        str(out_json),
        "--out",
        str(out_png),
    ]
    subprocess.run(plot_cmd, capture_output=True, text=True, check=True)
    assert out_png.exists() and out_png.stat().st_size > 1000


def test_plot_context_sweep(tmp_path: Path):
    out_json = tmp_path / "ctx_bench.json"
    out_png = tmp_path / "ctx_bench.png"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "benchmarks" / "run_benchmark.py"),
        "--scale",
        "tiny",
        "--models",
        "photon_recgen_parallel",
        "vanilla",
        "--regimes",
        "quick",
        "ctx1k",
        "--batch-sizes",
        "1",
        "--iters",
        "1",
        "--warmup",
        "1",
        "--dtype",
        "float32",
        "--out",
        str(out_json),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    # Force context-sweep condition (>= 3 prompt_lens or all ctx*) to verify context plotter path
    data = json.loads(out_json.read_text())
    for r in data["results"]:
        if r["regime"] == "quick":
            r["regime"] = "ctx32"
    out_json.write_text(json.dumps(data))

    plot_cmd = [
        sys.executable,
        str(repo_root / "benchmarks" / "plot_results.py"),
        str(out_json),
        "--out",
        str(out_png),
    ]
    subprocess.run(plot_cmd, capture_output=True, text=True, check=True)
    assert out_png.exists() and out_png.stat().st_size > 1000

