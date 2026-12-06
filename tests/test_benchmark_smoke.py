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
        p_seq = by_key[("photon_recgen_seq", b)]
        p_hg = by_key[("photon_hiergen_tf", b)]
        v = by_key[("vanilla", b)]
        assert p_par["status"] == "ok"
        assert p_seq["status"] == "ok"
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
        assert p_par["amortized_weight_bytes_per_token"] > 0
        assert p_seq["amortized_weight_bytes_per_token"] < p_seq["decode_active_model_bytes"] / b
        assert p_hg["amortized_weight_bytes_per_token"] < p_hg["decode_active_model_bytes"] / b
        assert p_par["amortized_weight_bytes_per_token"] < p_seq["amortized_weight_bytes_per_token"]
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


def test_amortized_hbm_bw_estimator():
    import jax
    import jax.numpy as jnp

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from benchmarks.run_benchmark import _estimate_weight_read_per_token, _median
    from photon_tpu import (
        PhotonConfig,
        VanillaConfig,
        compute_efficiency_metrics,
        count_params,
        detect_hardware_profile,
        init_photon_params,
        init_vanilla_params,
    )

    p_cfg = PhotonConfig.tpu_600m()
    v_cfg = VanillaConfig.tpu_600m()
    p_tree = jax.eval_shape(
        lambda: init_photon_params(jax.random.PRNGKey(0), p_cfg, dtype=jnp.bfloat16)
    )
    v_tree = jax.eval_shape(
        lambda: init_vanilla_params(jax.random.PRNGKey(0), v_cfg, dtype=jnp.bfloat16)
    )
    p_info = count_params(p_tree)
    v_info = count_params(v_tree)

    w_van = _estimate_weight_read_per_token("vanilla", v_cfg, v_info["breakdown"], 1, 2)
    w_seq = _estimate_weight_read_per_token(
        "photon_recgen_seq", p_cfg, p_info["breakdown"], 1, 2
    )
    w_hg = _estimate_weight_read_per_token(
        "photon_hiergen_tf", p_cfg, p_info["breakdown"], 1, 2
    )
    w_par = _estimate_weight_read_per_token(
        "photon_recgen_parallel", p_cfg, p_info["breakdown"], 1, 2
    )

    assert w_van == float(v_info["total"] * 2)
    assert 380e6 < w_seq < 420e6
    assert 435e6 < w_hg < 475e6
    assert 140e6 < w_par < 175e6

    profile = detect_hardware_profile("colab_v5e_1")
    eff = compute_efficiency_metrics(
        decode_tok_s=1000.0,
        state_bytes_per_sample=1e6,
        model_bytes=p_info["total"] * 2,
        kv_bytes_read_per_step=1e6,
        tokens_per_step=1.0,
        profile=profile,
        weight_bytes_per_token=w_seq,
    )
    assert abs(eff["analytical_hbm_bytes_per_token"] - (w_seq + 1e6)) < 1e-6

    assert _median([10.0, 100.0, 11.0]) == 11.0
    assert _median([10.0, 200.0, 14.0, 12.0]) == 13.0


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


def test_amortized_hbm_bw_estimator():
    import jax
    import jax.numpy as jnp

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from benchmarks.run_benchmark import _estimate_weight_read_per_token, _median
    from photon_tpu import (
        PhotonConfig,
        VanillaConfig,
        compute_efficiency_metrics,
        count_params,
        detect_hardware_profile,
        init_photon_params,
        init_vanilla_params,
    )

    p_cfg = PhotonConfig.tpu_600m()
    v_cfg = VanillaConfig.tpu_600m()
    p_tree = jax.eval_shape(
        lambda: init_photon_params(jax.random.PRNGKey(0), p_cfg, dtype=jnp.bfloat16)
    )
    v_tree = jax.eval_shape(
        lambda: init_vanilla_params(jax.random.PRNGKey(0), v_cfg, dtype=jnp.bfloat16)
    )
    p_info = count_params(p_tree)
    v_info = count_params(v_tree)

    w_van = _estimate_weight_read_per_token("vanilla", v_cfg, v_info["breakdown"], 1, 2)
    w_seq = _estimate_weight_read_per_token(
        "photon_recgen_seq", p_cfg, p_info["breakdown"], 1, 2
    )
    w_hg = _estimate_weight_read_per_token(
        "photon_hiergen_tf", p_cfg, p_info["breakdown"], 1, 2
    )
    w_par = _estimate_weight_read_per_token(
        "photon_recgen_parallel", p_cfg, p_info["breakdown"], 1, 2
    )

    assert w_van == float(v_info["total"] * 2)
    assert 380e6 < w_seq < 420e6
    assert 435e6 < w_hg < 475e6
    assert 140e6 < w_par < 175e6

    profile = detect_hardware_profile("colab_v5e_1")
    eff = compute_efficiency_metrics(
        decode_tok_s=1000.0,
        state_bytes_per_sample=1e6,
        model_bytes=p_info["total"] * 2,
        kv_bytes_read_per_step=1e6,
        tokens_per_step=1.0,
        profile=profile,
        weight_bytes_per_token=w_seq,
    )
    assert abs(eff["analytical_hbm_bytes_per_token"] - (w_seq + 1e6)) < 1e-6

    assert _median([10.0, 100.0, 11.0]) == 11.0
    assert _median([10.0, 200.0, 14.0, 12.0]) == 13.0

