"""Unit tests for phase ensembling and per-token oracle metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.eval_phase_ensembling import SUBSETS_P4, summarize_phase_nlls


def test_exact_probability_averaging_and_oracle():
    # Two tokens, P=4 phases:
    # token 0: probs = [0.5, 0.25, 0.25, 0.5] -> K2_staggered=[0,2] mean prob=0.375, K2_adj=[0,1] mean prob=0.375
    # token 1: probs = [0.2, 0.8, 0.4, 0.4]  -> K2_staggered=[0,2] mean prob=0.30, K2_adj=[0,1] mean prob=0.50
    probs = np.array(
        [
            [
                [0.5, 0.2],
                [0.25, 0.8],
                [0.25, 0.4],
                [0.5, 0.4],
            ]
        ],
        dtype=np.float64,
    )  # [N=1, P=4, T=2]
    nll = -np.log(probs)
    res = summarize_phase_nlls(nll, SUBSETS_P4, target_start=0)

    k2_stag = res["subsets"]["K2_staggered"]
    expected_ens_stag = 0.5 * (-math.log(0.375) - math.log(0.30))
    expected_oracle_stag = 0.5 * (-math.log(0.5) - math.log(0.4))
    assert math.isclose(k2_stag["ensemble_nll"], expected_ens_stag, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(k2_stag["per_token_oracle_nll"], expected_oracle_stag, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(k2_stag["best_single_phase_nll"], 0.5 * (-math.log(0.25) - math.log(0.4)), rel_tol=1e-9, abs_tol=1e-12)
    assert k2_stag["per_token_oracle_nll"] <= k2_stag["ensemble_nll"] <= k2_stag["mean_phase_nll"]

    k2_adj = res["subsets"]["K2_adjacent"]
    expected_ens_adj = 0.5 * (-math.log(0.375) - math.log(0.50))
    assert math.isclose(k2_adj["ensemble_nll"], expected_ens_adj, rel_tol=1e-9, abs_tol=1e-12)

    k4 = res["subsets"]["K4_all"]
    expected_ens_k4 = 0.5 * (-math.log(0.375) - math.log(0.45))
    expected_oracle_k4 = 0.5 * (-math.log(0.5) - math.log(0.8))
    assert math.isclose(k4["ensemble_nll"], expected_ens_k4, rel_tol=1e-9, abs_tol=1e-12)
    assert math.isclose(k4["per_token_oracle_nll"], expected_oracle_k4, rel_tol=1e-9, abs_tol=1e-12)


def test_identical_phases_collapse_gaps_to_zero():
    rng = np.random.default_rng(7)
    base = rng.uniform(0.5, 3.0, size=(3, 1, 16))
    nll = np.repeat(base, 4, axis=1)
    res = summarize_phase_nlls(nll, SUBSETS_P4, target_start=128)
    assert math.isclose(res["per_token_phase_std_mean"], 0.0, abs_tol=1e-12)
    for sub in res["subsets"].values():
        assert math.isclose(sub["jensen_gain_nats"], 0.0, abs_tol=1e-12)
        assert math.isclose(sub["oracle_over_ensemble_nats"], 0.0, abs_tol=1e-12)
