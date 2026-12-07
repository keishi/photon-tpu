"""Native JAX/XLA implementation of Fujitsu PHOTON (arXiv:2512.20687) for TPU."""

from .cache import HierarchicalCache, VanillaKVCache, memory_report
from .config import CONVERTER_ALIGNMENTS, FEEDBACK_MODES, L1_MODES, PhotonConfig, VanillaConfig
from .generate import (
    hierarchical_prefill,
    next_token_logits,
    photon_decode,
    photon_generate,
)
from .model import (
    PhotonParams,
    apply_latent_feedback,
    init_photon_params,
    latent_reconstruction_loss,
    normalized_latent_alignment_loss,
    photon_forward,
    photon_forward_block_feedback,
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
    "CONVERTER_ALIGNMENTS",
    "FEEDBACK_MODES",
    "L1_MODES",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "HierarchicalCache",
    "PhotonConfig",
    "PhotonParams",
    "VanillaConfig",
    "VanillaKVCache",
    "VanillaParams",
    "apply_latent_feedback",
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
    "normalized_latent_alignment_loss",
    "photon_decode",
    "photon_forward",
    "photon_forward_block_feedback",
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
