"""TPU hardware profiles, throughput-per-dollar, and roofline analytics."""

from __future__ import annotations

from dataclasses import dataclass

import jax

GIB = 1024**3


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    hourly_usd: float
    hbm_gib: float
    hbm_bw_gb_s: float
    peak_tflops_bf16: float
    num_chips: int


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "colab_v5e_1": HardwareProfile(
        name="colab_v5e_1",
        hourly_usd=0.45,
        hbm_gib=16.0,
        hbm_bw_gb_s=819.0,
        peak_tflops_bf16=197.0,
        num_chips=1,
    ),
    "colab_v2_8": HardwareProfile(
        name="colab_v2_8",
        hourly_usd=0.18,
        hbm_gib=64.0,
        hbm_bw_gb_s=2400.0,
        peak_tflops_bf16=180.0,
        num_chips=8,
    ),
    "gcp_v5e_1": HardwareProfile(
        name="gcp_v5e_1",
        hourly_usd=1.20,
        hbm_gib=16.0,
        hbm_bw_gb_s=819.0,
        peak_tflops_bf16=197.0,
        num_chips=1,
    ),
    "gcp_v5e_1_dws": HardwareProfile(
        name="gcp_v5e_1_dws",
        hourly_usd=0.60,
        hbm_gib=16.0,
        hbm_bw_gb_s=819.0,
        peak_tflops_bf16=197.0,
        num_chips=1,
    ),
    "colab_v6e_1": HardwareProfile(
        name="colab_v6e_1",
        hourly_usd=0.41,
        hbm_gib=32.0,
        hbm_bw_gb_s=1640.0,
        peak_tflops_bf16=918.0,
        num_chips=1,
    ),
    "gcp_v6e_1": HardwareProfile(
        name="gcp_v6e_1",
        hourly_usd=2.70,
        hbm_gib=32.0,
        hbm_bw_gb_s=1640.0,
        peak_tflops_bf16=918.0,
        num_chips=1,
    ),
    "local_rtx_5090": HardwareProfile(
        name="local_rtx_5090",
        hourly_usd=0.60,
        hbm_gib=32.0,
        hbm_bw_gb_s=1792.0,
        peak_tflops_bf16=209.5,
        num_chips=1,
    ),
    "local_rtx_4090": HardwareProfile(
        name="local_rtx_4090",
        hourly_usd=0.40,
        hbm_gib=24.0,
        hbm_bw_gb_s=1008.0,
        peak_tflops_bf16=165.2,
        num_chips=1,
    ),
    "local_gpu": HardwareProfile(
        name="local_gpu",
        hourly_usd=0.50,
        hbm_gib=24.0,
        hbm_bw_gb_s=1000.0,
        peak_tflops_bf16=165.0,
        num_chips=1,
    ),
    "local_cpu": HardwareProfile(
        name="local_cpu",
        hourly_usd=0.10,
        hbm_gib=64.0,
        hbm_bw_gb_s=80.0,
        peak_tflops_bf16=2.0,
        num_chips=1,
    ),
}


def detect_hardware_profile(override_name: str | None = None) -> HardwareProfile:
    if override_name is not None:
        if override_name not in HARDWARE_PROFILES:
            raise ValueError(
                f"unknown hardware profile {override_name!r}; choose from "
                f"{sorted(HARDWARE_PROFILES)}"
            )
        return HARDWARE_PROFILES[override_name]

    devices = jax.devices()
    n = len(devices)
    kind = (devices[0].device_kind or "").lower()
    if "v6" in kind or "trillium" in kind:
        return HARDWARE_PROFILES["colab_v6e_1"]
    if "v5" in kind:
        return HARDWARE_PROFILES["colab_v5e_1"]
    if "v2" in kind or ("tpu" in kind and n == 8):
        return HARDWARE_PROFILES["colab_v2_8"]
    if "tpu" in kind:
        return HARDWARE_PROFILES["colab_v5e_1"]
    if "5090" in kind:
        return HARDWARE_PROFILES["local_rtx_5090"]
    if "4090" in kind:
        return HARDWARE_PROFILES["local_rtx_4090"]
    if (
        jax.default_backend() == "gpu"
        or "rtx" in kind
        or "geforce" in kind
        or "nvidia" in kind
        or "a100" in kind
        or "h100" in kind
        or "l4" in kind
        or "t4" in kind
    ):
        return HARDWARE_PROFILES["local_gpu"]
    return HARDWARE_PROFILES["local_cpu"]


def compute_efficiency_metrics(
    decode_tok_s: float,
    state_bytes_per_sample: float,
    model_bytes: int,
    kv_bytes_read_per_step: float,
    tokens_per_step: float,
    profile: HardwareProfile,
    hourly_usd_override: float | None = None,
    flops_per_token: float = 0.0,
    weight_bytes_per_token: float | None = None,
) -> dict[str, float]:
    """Compute throughput-per-dollar, TPM, analytical HBM BW, and MXU utilization."""
    hourly_usd = (
        hourly_usd_override if hourly_usd_override is not None else profile.hourly_usd
    )
    tokens_per_dollar = (decode_tok_s * 3600.0) / hourly_usd if hourly_usd > 0 else 0.0
    usd_per_1m_tokens = (
        (1e6 / tokens_per_dollar) if tokens_per_dollar > 0 else float("inf")
    )
    state_gib = state_bytes_per_sample / GIB
    tpm_state = (decode_tok_s / 1e3) / state_gib if state_gib > 0 else 0.0

    # Analytical HBM read traffic per token: amortized weights + active KV read
    if weight_bytes_per_token is not None:
        hbm_bytes_per_token = weight_bytes_per_token + (
            kv_bytes_read_per_step / max(tokens_per_step, 1.0)
        )
    else:
        hbm_bytes_per_token = (model_bytes + kv_bytes_read_per_step) / max(
            tokens_per_step, 1.0
        )
    achieved_hbm_gb_s = (decode_tok_s * hbm_bytes_per_token) / 1e9
    bw_utilization = (
        achieved_hbm_gb_s / profile.hbm_bw_gb_s if profile.hbm_bw_gb_s > 0 else 0.0
    )

    achieved_tflops = (decode_tok_s * flops_per_token) / 1e12
    mxu_utilization = (
        achieved_tflops / profile.peak_tflops_bf16
        if profile.peak_tflops_bf16 > 0
        else 0.0
    )

    return {
        "hourly_usd": hourly_usd,
        "tokens_per_dollar": tokens_per_dollar,
        "usd_per_1m_tokens": usd_per_1m_tokens,
        "tpm_state": tpm_state,
        "analytical_hbm_bytes_per_token": hbm_bytes_per_token,
        "achieved_hbm_gb_s": achieved_hbm_gb_s,
        "hbm_bw_utilization": bw_utilization,
        "analytical_flops_per_token": flops_per_token,
        "achieved_tflops": achieved_tflops,
        "mxu_utilization": mxu_utilization,
    }
