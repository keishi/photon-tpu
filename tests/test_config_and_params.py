"""Tests for config validation and zero-allocation parameter count parity."""

import jax
import pytest

from photon_tpu import (
    PhotonConfig,
    VanillaConfig,
    count_params,
    init_photon_params,
    init_vanilla_params,
)


def test_config_validation_errors():
    with pytest.raises(ValueError, match="num_levels"):
        PhotonConfig(num_levels=0)
    with pytest.raises(ValueError, match="must match at latent level"):
        PhotonConfig(
            num_levels=2,
            encoder_hidden_sizes=(16, 32, 64),
            decoder_hidden_sizes=(16, 48, 64),
        )
    with pytest.raises(ValueError, match="pure_concat"):
        PhotonConfig(
            num_levels=2,
            chunk_sizes=(4, 4),
            encoder_hidden_sizes=(16, 32, 64),
            decoder_hidden_sizes=(16, 32, 64),
            chunker_types=("pure_concat", "concat"),
        )
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        PhotonConfig(
            num_levels=2,
            encoder_hidden_sizes=(16, 64, 64),
            decoder_hidden_sizes=(64, 64, 64),
            tie_word_embeddings=True,
        )


def test_config_hashable_for_jit():
    c1 = PhotonConfig.tiny()
    c2 = PhotonConfig.tiny()
    assert c1 == c2
    assert hash(c1) == hash(c2)
    v1 = VanillaConfig.tiny()
    v2 = VanillaConfig.tiny()
    assert v1 == v2
    assert hash(v1) == hash(v2)


def test_paper_param_counts_eval_shape():
    v_tree = jax.eval_shape(
        lambda: init_vanilla_params(jax.random.PRNGKey(0), VanillaConfig.paper_600m())
    )
    assert count_params(v_tree)["total"] == 610_915_968

    for preset_fn in (
        PhotonConfig.paper_600m,
        PhotonConfig.paper_900m,
        PhotonConfig.paper_1200m,
        PhotonConfig.tpu_600m,
    ):
        cfg = preset_fn()
        p_tree = jax.eval_shape(
            lambda c=cfg: init_photon_params(jax.random.PRNGKey(0), c)
        )
        total = count_params(p_tree)["total"]
        assert total > 500_000_000


def test_param_count_matches_verify_photon():
    torch = pytest.importorskip("torch")
    photon = pytest.importorskip("photon")
    import photon.baselines

    with torch.device("meta"):
        t_vanilla = photon.baselines.VanillaForCausalLM(
            photon.baselines.VanillaConfig(
                vocab_size=32000,
                hidden_size=1664,
                num_layers=16,
                num_heads=32,
                intermediate_size=4096,
                tie_word_embeddings=False,
                max_position_embeddings=2048,
            )
        )
        t_photon = photon.PhotonForCausalLM(photon.PhotonConfig.paper_600m())

    j_vanilla = jax.eval_shape(
        lambda: init_vanilla_params(jax.random.PRNGKey(0), VanillaConfig.paper_600m())
    )
    j_photon = jax.eval_shape(
        lambda: init_photon_params(jax.random.PRNGKey(0), PhotonConfig.paper_600m())
    )

    t_v_count = sum(p.numel() for p in t_vanilla.parameters())
    t_p_count = sum(p.numel() for p in t_photon.parameters())
    assert count_params(j_vanilla)["total"] == t_v_count
    assert count_params(j_photon)["total"] == t_p_count
