"""TVN alignment fitted on control wells."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from genetic_perturbation_playground.data.alignment import tvn


def toy(seed=0, n_exp=2, plates=2, controls=4, treatments=3, d=5):
    """Wells on `n_exp` experiments x `plates` plates; plate offsets differ."""
    rng = np.random.default_rng(seed)
    rows, values = [], []
    for e in range(n_exp):
        for p in range(plates):
            offset = rng.normal(size=d) * 3
            for i in range(controls + treatments):
                kind = "empty_control" if i < controls else "treatment"
                rows.append((f"e{e}", f"e{e}_{p}", kind))
                values.append(offset + rng.normal(size=d))
    obs = pd.DataFrame(rows, columns=["experiment_batch", "batch", "well_type"])
    obs.index = obs.index.astype(str)
    return ad.AnnData(np.array(values, dtype=np.float32), obs=obs)


def test_tvn_fit_ignores_treatment_wells():
    data = toy()
    changed = data.copy()
    treated = (changed.obs.well_type == "treatment").to_numpy()
    changed.X[treated] += 100.0
    ctrl = ~treated
    np.testing.assert_allclose(tvn(data).X[ctrl], tvn(changed).X[ctrl], rtol=1e-5)


@pytest.mark.parametrize("unit, column", [("plate", "batch"), ("experiment", "experiment_batch")])
def test_tvn_centre_scale_standardises_each_groups_controls(unit, column):
    out = tvn(toy(), centre_scale=unit, coral="none")
    ctrl = out[out.obs.well_type == "empty_control"]
    for _, rows in ctrl.obs.groupby(column, observed=True).indices.items():
        np.testing.assert_allclose(ctrl.X[rows].mean(0), 0, atol=1e-5)
        np.testing.assert_allclose(ctrl.X[rows].std(0, ddof=1), 1, rtol=1e-4)


def test_tvn_coral_with_one_group_changes_nothing():
    data = toy(n_exp=1)
    np.testing.assert_allclose(
        tvn(data, centre_scale="none", coral="experiment").X,
        tvn(data, centre_scale="none", coral="none").X,
        rtol=1e-4,
        atol=1e-5,
    )


def test_tvn_coral_matches_formula_for_two_groups():
    from scipy.linalg import fractional_matrix_power

    data = toy(n_exp=2, plates=1, controls=6, d=3)
    base = tvn(data, coral="none").X.astype(np.float64)
    ctrl = data.obs.well_type.eq("empty_control").to_numpy()
    ridge = 0.5 * np.eye(data.n_vars)
    target = fractional_matrix_power(np.cov(base[ctrl], rowvar=False) + ridge, 0.5)
    expected = base.copy()
    covariances = []
    for group in data.obs.experiment_batch.unique():
        rows = data.obs.experiment_batch.eq(group).to_numpy()
        source = np.cov(base[rows & ctrl], rowvar=False)
        covariances.append(source)
        expected[rows] = base[rows] @ fractional_matrix_power(source + ridge, -0.5) @ target
    assert not np.allclose(covariances[0], covariances[1])
    assert not np.allclose(expected, base)
    np.testing.assert_allclose(tvn(data).X, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("n_controls", [0, 1])
def test_tvn_rejects_fewer_than_two_global_controls(n_controls):
    data = toy(n_exp=1, plates=1, controls=n_controls, d=2)
    with pytest.raises(ValueError, match="global.*fewer than 2"):
        tvn(data, centre_scale="none", coral="none")


def test_tvn_rejects_groups_with_fewer_than_two_controls():
    with pytest.raises(ValueError, match="fewer than 2"):
        tvn(toy(controls=1), centre_scale="plate")


@pytest.mark.parametrize("coral", ["none", "experiment"])
def test_tvn_rejects_zero_variance_with_full_global_rank(coral):
    data = toy()
    ctrl = data.obs.well_type.eq("empty_control").to_numpy()
    rows = np.flatnonzero(ctrl & data.obs.batch.eq("e0_0").to_numpy())
    data.X[rows] = data.X[rows[0]]
    controls = data.X[ctrl].astype(np.float64)
    assert np.linalg.matrix_rank(controls - controls.mean(0)) == data.n_vars
    with pytest.raises(ValueError, match="zero variance.*e0_0.*axes"):
        tvn(data, coral=coral)


def test_tvn_rejects_rank_deficient_global_controls():
    data = toy()
    ctrl = data.obs.well_type.eq("empty_control").to_numpy()
    data.X[ctrl, -1] = data.X[ctrl, 0]
    with pytest.raises(ValueError, match="rank-deficient global controls"):
        tvn(data)


def test_tvn_rejects_too_few_global_controls_for_full_dimension():
    with pytest.raises(ValueError, match="rank-deficient global controls"):
        tvn(toy(n_exp=1, plates=1, controls=3, d=5))


@pytest.mark.parametrize("option", [{"centre_scale": "well"}, {"coral": "site"}])
def test_tvn_rejects_unknown_options(option):
    with pytest.raises(ValueError, match="unknown"):
        tvn(toy(), **option)
