"""Exact numerical parity tests against arumada-5u/verify-photon (PyTorch)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

torch = pytest.importorskip("torch")
photon_pkg = pytest.importorskip("photon")

from photon import PhotonConfig as TorchPhotonConfig
from photon import PhotonForCausalLM as TorchPhotonForCausalLM
from photon.baselines import VanillaConfig as TorchVanillaConfig
from photon.baselines import VanillaForCausalLM as TorchVanillaForCausalLM
from photon.baselines import vanilla_generate as torch_vanilla_generate
from photon.generation import photon_generate as torch_photon_generate

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    photon_forward,
    photon_generate,
    photon_params_from_torch,
    vanilla_forward,
    vanilla_generate,
    vanilla_params_from_torch,
)


def _pair_configs(asymmetric: bool):
    if asymmetric:
        t_cfg = TorchPhotonConfig(
            vocab_size=128,
            num_levels=2,
            chunk_sizes=[4, 4],
            encoder_hidden_sizes=[16, 64, 64],
            decoder_hidden_sizes=[64, 64, 64],
            encoder_layers=[2, 2],
            decoder_layers=[2, 2],
            chunker_types=["pure_concat", "paper_concat"],
            converter_prefix_lengths=[2, 2],
            num_heads=4,
            intermediate_size=128,
            tie_word_embeddings=False,
            max_position_embeddings=256,
        )
        j_cfg = PhotonConfig(
            vocab_size=128,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(16, 64, 64),
            decoder_hidden_sizes=(64, 64, 64),
            encoder_layers=(2, 2),
            decoder_layers=(2, 2),
            chunker_types=("pure_concat", "paper_concat"),
            converter_prefix_lengths=(2, 2),
            num_heads=4,
            intermediate_size=128,
            tie_word_embeddings=False,
            max_position_embeddings=256,
        )
    else:
        t_cfg = TorchPhotonConfig(
            vocab_size=128,
            num_levels=2,
            chunk_sizes=[4, 4],
            hidden_sizes=[32, 48, 64],
            encoder_layers=[2, 2],
            decoder_layers=[3, 2],
            chunker_types=["concat", "concat"],
            converter_prefix_lengths=[2, 2],
            num_heads=4,
            tie_word_embeddings=True,
            max_position_embeddings=256,
        )
        j_cfg = PhotonConfig(
            vocab_size=128,
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(32, 48, 64),
            decoder_hidden_sizes=(32, 48, 64),
            encoder_layers=(2, 2),
            decoder_layers=(3, 2),
            chunker_types=("concat", "concat"),
            converter_prefix_lengths=(2, 2),
            num_heads=4,
            tie_word_embeddings=True,
            max_position_embeddings=256,
        )
    return t_cfg, j_cfg


@pytest.mark.parametrize("asymmetric", [False, True])
def test_photon_forward_and_generation_parity(asymmetric):
    torch.manual_seed(0)
    t_cfg, j_cfg = _pair_configs(asymmetric)
    t_model = TorchPhotonForCausalLM(t_cfg).eval()
    j_params = photon_params_from_torch(t_model.state_dict(), j_cfg, dtype=jnp.float32)

    t_ids = torch.randint(0, j_cfg.vocab_size, (2, 19), dtype=torch.long)
    j_ids = jnp.asarray(t_ids.numpy(), dtype=jnp.int32)

    with torch.no_grad():
        t_out = t_model(t_ids, return_dict=True)
    j_out = photon_forward(j_params, j_cfg, j_ids)

    np.testing.assert_allclose(
        np.asarray(j_out.logits), t_out.logits.numpy(), atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        float(j_out.recursive_loss),
        float(t_out.recursive_loss),
        atol=1e-4,
        rtol=1e-4,
    )

    # HierGen teacher-forced parity
    with torch.no_grad():
        t_hier = torch_photon_generate(t_model, t_ids, 18, mode="hiergen_teacher_forced")
    j_hier = photon_generate(
        j_params, j_cfg, j_ids, 18, mode="hiergen_teacher_forced", parallel_chunks=False
    )
    np.testing.assert_array_equal(np.asarray(j_hier), t_hier.numpy())

    # RecGen sequential & parallel parity
    t_aligned = torch.randint(0, j_cfg.vocab_size, (2, 16), dtype=torch.long)
    j_aligned = jnp.asarray(t_aligned.numpy(), dtype=jnp.int32)
    with torch.no_grad():
        t_rec_seq = torch_photon_generate(
            t_model, t_aligned, 32, mode="recgen", parallel_chunks=False
        )
        t_rec_par = torch_photon_generate(
            t_model, t_aligned, 32, mode="recgen", parallel_chunks=True
        )
    j_rec_seq = photon_generate(
        j_params, j_cfg, j_aligned, 32, mode="recgen", parallel_chunks=False
    )
    j_rec_par = photon_generate(
        j_params, j_cfg, j_aligned, 32, mode="recgen", parallel_chunks=True
    )

    np.testing.assert_array_equal(np.asarray(j_rec_seq), t_rec_seq.numpy())
    np.testing.assert_array_equal(np.asarray(j_rec_par), t_rec_par.numpy())


def test_vanilla_forward_and_generation_parity():
    torch.manual_seed(1)
    t_cfg = TorchVanillaConfig(
        vocab_size=128,
        hidden_size=48,
        num_layers=3,
        num_heads=4,
        intermediate_size=96,
        tie_word_embeddings=False,
        max_position_embeddings=256,
    )
    j_cfg = VanillaConfig(
        vocab_size=128,
        hidden_size=48,
        num_layers=3,
        num_heads=4,
        intermediate_size=96,
        tie_word_embeddings=False,
        max_position_embeddings=256,
    )
    t_model = TorchVanillaForCausalLM(t_cfg).eval()
    j_params = vanilla_params_from_torch(t_model.state_dict(), j_cfg, dtype=jnp.float32)

    t_ids = torch.randint(0, j_cfg.vocab_size, (2, 15), dtype=torch.long)
    j_ids = jnp.asarray(t_ids.numpy(), dtype=jnp.int32)

    with torch.no_grad():
        t_logits = t_model(t_ids).logits.numpy()
        t_gen = torch_vanilla_generate(t_model, t_ids, 20).numpy()

    j_logits = np.asarray(vanilla_forward(j_params, j_cfg, j_ids))
    j_gen = np.asarray(vanilla_generate(j_params, j_cfg, j_ids, 20))

    np.testing.assert_allclose(j_logits, t_logits, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(j_gen, t_gen)
