"""Tests for the hybrid bridge with a coefficient block per control kind."""

import numpy as np
import pytest
import torch

from genetic_perturbation_playground.model.kind_block_bridge import KindBlockHybrid
from genetic_perturbation_playground.model.proxy_unconfounded_neural import (
    NeuralHybridEmbeddingBridge,
)

SETTINGS = dict(
    width_w=6,
    depth=1,
    n_steps=3,
    cross_fit_folds=2,
    reg=1e-3,
    deviation_reg=1e-2,
    linear_reg=1e-2,
    intercept_reg=1e-8,
    seed=0,
    device="cpu",
)


def environments(n_kinds, D=6, G=4, J=5, d=3, seed=0):
    """Return xs, ys and controls [w, kind] for D environments."""
    rng = np.random.default_rng(seed)
    xs, ys, ws = [], [], []
    for e in range(D):
        xs.append(np.eye(G)[rng.choice(G, 3, replace=False)])
        ys.append(rng.normal(size=(3, J)))
        rows = [np.c_[rng.normal(size=(4, d)) + 0.1 * e, np.full(4, k)] for k in range(n_kinds)]
        ws.append(np.concatenate(rows))
    return xs, ys, ws


@pytest.mark.parametrize("shared_networks", [False, True])
def test_one_kind_matches_the_hybrid_for_both_network_options(shared_networks):
    xs, ys, ws = environments(1)
    plain = NeuralHybridEmbeddingBridge(n_features_w=2, **SETTINGS).fit(
        xs, ys, [w[:, :-1] for w in ws]
    )
    blocks = KindBlockHybrid(
        n_kinds=1, features_per_kind=2, shared_networks=shared_networks, **SETTINGS
    )
    blocks.fit(xs, ys, ws)
    for w in ws:
        np.testing.assert_allclose(
            blocks.predict(np.eye(4), w), plain.predict(np.eye(4), w[:, :-1]), rtol=1e-6, atol=1e-8
        )


def test_per_kind_builds_a_network_pair_per_kind():
    xs, ys, ws = environments(2)
    model = KindBlockHybrid(n_kinds=2, features_per_kind=2, **SETTINGS).fit(xs, ys, ws)
    assert set(model.psi_) == {"shared_0", "deviation_0", "shared_1", "deviation_1"}


def test_shared_builds_one_network_pair():
    xs, ys, ws = environments(2)
    model = KindBlockHybrid(n_kinds=2, features_per_kind=2, shared_networks=True, **SETTINGS).fit(
        xs, ys, ws
    )
    assert set(model.psi_) == {"shared", "deviation"}


@pytest.mark.parametrize("shared_networks", [False, True])
def test_each_kind_has_its_own_coefficients(shared_networks):
    xs, ys, ws = environments(2)
    model = KindBlockHybrid(
        n_kinds=2, features_per_kind=2, shared_networks=shared_networks, **SETTINGS
    )
    model.fit(xs, ys, ws)
    assert model.n_features_w == 4
    assert model.shared_coef_.shape[0] == 4 + model.control_basis_.shape[1]
    assert model.deviation_coef_.shape[1] == 4
    with torch.no_grad():
        pred = model.predict_mixture(np.eye(4), ws, np.full(len(ws), 1 / len(ws)))
    assert np.asarray(pred).shape == (4, 5) and np.isfinite(pred).all()


def test_environment_missing_a_kind_raises():
    xs, ys, ws = environments(2)
    ws[0] = ws[0][ws[0][:, -1] == 0]
    with pytest.raises(ValueError, match="every environment needs wells of every control kind"):
        KindBlockHybrid(n_kinds=2, features_per_kind=2, **SETTINGS).fit(xs, ys, ws)
