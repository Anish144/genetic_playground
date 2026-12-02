"""Tests for the RxRx3-core block-proxy recall experiment."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from genetic_perturbation_playground.experiments import rxrx3_blocks as rb

KIND_WELLS = {"empty_control": 4, "positive_control": 2, "intron_control": 2, "exon_control": 1}


def tiny_wells(n_plates=3, n_guides=4, J=3, seed=0, missing=None):
    """Return a small RxRx3-core-like AnnData.

    Every plate has wells of each control kind and two wells of each of three
    guides. ``missing=(plate, well_type)`` removes that kind from that plate.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_plates):
        for kind, n in KIND_WELLS.items():
            if missing != (f"p{p}", kind):
                rows += [(kind, f"p{p}", kind.upper(), None)] * n
        for g in rng.choice(n_guides, 3, replace=False):
            rows += [("treatment", f"p{p}", f"guide{g}", f"GENE{g}")] * 2
    obs = pd.DataFrame(rows, columns=["well_type", "batch", "perturbation", "gene"])
    obs.index = obs.index.astype(str)
    return ad.AnnData(X=rng.normal(size=(len(obs), J)), obs=obs)


def block_data(Y, gi, ei, means, G, D):
    """Return BlockData for direct tests of the linear models."""
    return rb.BlockData(
        Y=Y,
        n=np.ones(len(Y)),
        gi=gi,
        ei=ei,
        labels=np.array([f"g{i}" for i in range(G)]),
        plates=np.array([f"p{d}" for d in range(D)]),
        kinds=["positive"] * len(means),
        means=means,
        wells=[],
    )


def test_prepare_keeps_kind_order_and_drops_empty_under_tvn():
    assert rb.proxy_kinds("tvn", "all_kinds") == ["positive", "intron", "exon"]
    assert rb.proxy_kinds("tvn", "positive") == ["positive"]


def test_prepare_keeps_empty_under_whiten():
    data = rb.prepare(tiny_wells(), "whiten", "all_kinds")
    assert data.kinds == ["empty", "positive", "intron", "exon"]
    assert len(data.means) == 4 and data.means[0].shape == (3, 3)
    assert sorted(np.unique(data.wells[0][:, -1])) == [0, 1, 2, 3]


def test_prepare_rejects_plate_missing_a_kind():
    with pytest.raises(ValueError, match="p1.*empty"):
        rb.prepare(tiny_wells(missing=("p1", "empty_control")), "whiten", "all_kinds")


def test_prepare_drops_plates_missing_a_required_kind():
    data = rb.prepare(tiny_wells(missing=("p1", "intron_control")), "whiten", "positive")
    assert list(data.plates) == ["p0", "p2"]


def test_whiten_makes_empty_wells_mean_zero_identity_covariance():
    adata = tiny_wells(n_plates=6)
    X = rb.align(adata, "whiten")
    empty = X[adata.obs.well_type.to_numpy() == "empty_control"]
    np.testing.assert_allclose(empty.mean(0), 0, atol=1e-10)
    np.testing.assert_allclose(np.cov(empty, rowvar=False), np.eye(3), atol=1e-8)


def test_guide_folds_balance_each_guide():
    gi = np.repeat(np.arange(5), [7, 3, 4, 9, 2])
    folds = rb.guide_folds(gi, 5, seed=3)
    for g in range(5):
        counts = np.bincount(folds[gi == g], minlength=3)
        assert counts.max() - counts.min() <= 1
    np.testing.assert_array_equal(folds, rb.guide_folds(gi, 5, seed=3))


def test_shift_recovers_additive_plate_effect():
    rng = np.random.default_rng(0)
    G, D, J = 4, 6, 3
    gi, ei = np.repeat(np.arange(G), D), np.tile(np.arange(D), G)
    a, m = rng.normal(size=(G, J)), rng.normal(size=(D, J))
    data = block_data(a[gi] + m[ei], gi, ei, [m], G, D)
    a_hat, effect = rb.fit_linear(data, "shift", 0.0, np.ones(len(gi), bool))
    np.testing.assert_allclose(a_hat, a, atol=1e-10)
    np.testing.assert_allclose(effect(np.arange(D)), m, atol=1e-12)


def test_full_ridge_matches_closed_form():
    rng = np.random.default_rng(1)
    G, D, J = 4, 10, 3
    gi, ei = np.repeat(np.arange(G), D), np.tile(np.arange(D), G)
    a, m, B = rng.normal(size=(G, J)), rng.normal(size=(D, J)), rng.normal(size=(J, J))
    data = block_data(a[gi] + m[ei] @ B, gi, ei, [m], G, D)
    a_hat, effect = rb.fit_linear(data, "full", 1e-12, np.ones(len(gi), bool))
    np.testing.assert_allclose(a_hat[gi] + effect(ei), data.Y, atol=1e-6)


def test_heldout_error_skips_guides_without_heldout_pairs():
    Y = np.array([[1.0], [3.0], [10.0]])
    pred = np.zeros((3, 1))
    gi = np.array([0, 0, 1])
    mask = np.array([True, True, False])  # guide 1 has no held-out pair
    assert rb.heldout_guide_error(pred, Y, gi, mask, n_guides=2) == pytest.approx(4.0)


def test_score_auc_is_half_for_random_profiles():
    rng = np.random.default_rng(0)
    G = 200
    labels = np.array([f"g{i}" for i in range(G)])
    genes = pd.Series([f"GENE{i}" for i in range(G)], index=labels)
    pairs = pd.DataFrame(
        {
            "entity1": [f"GENE{i}" for i in range(0, G, 2)],
            "entity2": [f"GENE{i}" for i in range(1, G, 2)],
        }
    )
    table = rb.score(rng.normal(size=(G, 8)), labels, genes, {"DB": pairs})
    assert list(table.columns) == ["db", "recall", "auc"]
    assert abs(table.auc.iloc[0] - 0.5) < 0.05


def test_neural_candidates_match_the_report():
    positive = rb.neural_candidates("positive")
    assert len(positive) == 13
    assert positive[0] == {
        "deviation_reg": 1e-2,
        "reg": 1e-3,
        "width_w": 128,
        "features_per_kind": 32,
    }
    all_kinds = rb.neural_candidates("all_kinds")
    assert len(all_kinds) == 13 and all_kinds[0]["features_per_kind"] == 16
    assert {c["features_per_kind"] for c in all_kinds} <= {8, 16}
    assert len({tuple(c.values()) for c in all_kinds}) == 13


def test_tune_neural_runs_on_tiny_data_and_picks_lowest_error():
    data = rb.prepare(tiny_wells(n_plates=6), "whiten", "all_kinds")
    candidate = {"deviation_reg": 1e-2, "reg": 1e-3, "width_w": 4, "features_per_kind": 2}
    table, best, profile = rb.tune_neural(
        data, shared_networks=True, device="cpu", candidates=[candidate], checkpoints=(1, 2)
    )
    assert list(table.steps) == [1, 2]
    assert best["heldout_error"] == table.heldout_error.min()
    assert profile.shape == (len(data.labels), 3) and np.isfinite(profile).all()


def load_script():
    """Import scripts/rxrx3_core/block_proxy_recall.py, which is not a package."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "rxrx3_core" / "block_proxy_recall.py"
    spec = importlib.util.spec_from_file_location("block_proxy_recall", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE_ARGS = ["--alignment", "whiten", "--proxies", "all_kinds"]


def test_cli_rejects_networks_for_linear():
    script = load_script()
    with pytest.raises(SystemExit):
        script.parse_args([*BASE_ARGS, "--models", "linear", "--networks", "shared"])
    assert script.parse_args([*BASE_ARGS, "--models", "neural"]).networks == "per_kind"


def test_main_refuses_existing_output(tmp_path):
    script = load_script()
    argv = [*BASE_ARGS, "--models", "linear", "--out", str(tmp_path)]
    folder = tmp_path / script.run_settings(script.parse_args(argv))["name"]
    folder.mkdir()
    with pytest.raises(SystemExit, match=str(folder)):
        script.main(argv, load=lambda: pytest.fail("must not load data"))


def test_smoke_settings_only_shrink_the_run():
    script = load_script()
    full = script.run_settings(script.parse_args([*BASE_ARGS, "--models", "neural"]))
    smoke = script.run_settings(script.parse_args([*BASE_ARGS, "--models", "neural", "--smoke"]))
    assert full == {
        "name": "whiten_all_kinds_neural_per_kind_s0",
        "n_plates": None,
        "n_candidates": None,
        "checkpoints": (5, 20, 40, 100),
    }
    assert smoke == {
        "name": "whiten_all_kinds_neural_per_kind_s0_smoke",
        "n_plates": 60,
        "n_candidates": 1,
        "checkpoints": (1, 2),
    }


def test_git_state_flags_uncommitted_changes(tmp_path):
    import subprocess

    script = load_script()
    assert script.git_state(tmp_path) == {"git_commit": "unknown", "git_dirty": None}
    run = lambda *a: subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)  # noqa: E731
    run("init")
    (tmp_path / "f.txt").write_text("a")
    run("add", "f.txt")
    run("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "x")
    clean = script.git_state(tmp_path)
    assert len(clean["git_commit"]) == 40 and clean["git_dirty"] is False
    (tmp_path / "f.txt").write_text("b")
    assert script.git_state(tmp_path)["git_dirty"] is True
