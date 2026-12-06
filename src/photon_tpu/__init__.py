"""Native JAX/XLA implementation of Fujitsu PHOTON (arXiv:2512.20687) for TPU."""

from .cache import HierarchicalCache, VanillaKVCache, memory_report
from .config import PhotonConfig, VanillaConfig
from .generate import (
    hierarchical_prefill,
    next_token_logits,
    photon_decode,
    photon_generate,
)
from .model import (
    PhotonParams,
    init_photon_params,
    latent_reconstruction_loss,
    photon_forward,
    photon_forward_recgen_train,
)
from .pricing import (
    HARDWARE_PROFILES,
    HardwareProfile,
    compute_efficiency_metrics,
    detect_hardware_profile,
)
from .sharding import make_data_parallel_mesh, replicate_params, shard_batch
from .vanilla import (
    VanillaParams,
    init_vanilla_params,
    vanilla_decode_scan,
    vanilla_forward,
    vanilla_generate,
    vanilla_prefill,
)
from .weights import (
    count_params,
    count_recgen_decode_params,
    photon_params_from_torch,
    vanilla_params_from_torch,
)

__all__ = [
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "HierarchicalCache",
    "PhotonConfig",
    "PhotonParams",
    "VanillaConfig",
    "VanillaKVCache",
    "VanillaParams",
    "compute_efficiency_metrics",
    "count_params",
    "count_recgen_decode_params",
    "detect_hardware_profile",
    "hierarchical_prefill",
    "init_photon_params",
    "init_vanilla_params",
    "latent_reconstruction_loss",
    "make_data_parallel_mesh",
    "memory_report",
    "next_token_logits",
    "photon_decode",
    "photon_forward",
    "photon_forward_recgen_train",
    "photon_generate",
    "photon_params_from_torch",
    "replicate_params",
    "shard_batch",
    "vanilla_decode_scan",
    "vanilla_forward",
    "vanilla_generate",
    "vanilla_params_from_torch",
    "vanilla_prefill",
]
