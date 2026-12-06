"""Multi-device TPU data-parallel mesh and sharding helpers."""

from __future__ import annotations

from typing import Any

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def make_data_parallel_mesh(devices: list | None = None) -> Mesh:
    """Create a 1D ``('data',)`` mesh over available JAX devices."""
    devs = jax.devices() if devices is None else list(devices)
    return Mesh(devs, axis_names=("data",))


def replicate_params(params: Any, mesh: Mesh) -> Any:
    """Replicate a parameter PyTree across all devices in ``mesh``."""
    replicated = NamedSharding(mesh, P())
    return jax.device_put(params, replicated)


def shard_batch(arr: jax.Array, mesh: Mesh) -> jax.Array:
    """Shard a batch-leading tensor along ``'data'`` when divisible, else replicate."""
    n_dev = len(mesh.devices)
    if n_dev > 1 and arr.ndim >= 1 and arr.shape[0] % n_dev == 0:
        spec = P("data", *([None] * (arr.ndim - 1)))
        return jax.device_put(arr, NamedSharding(mesh, spec))
    return jax.device_put(arr, NamedSharding(mesh, P()))


def batch_sharding(batch_size: int, ndim: int, mesh: Mesh) -> NamedSharding:
    n_dev = len(mesh.devices)
    if n_dev > 1 and batch_size % n_dev == 0:
        return NamedSharding(mesh, P("data", *([None] * (ndim - 1))))
    return NamedSharding(mesh, P())
