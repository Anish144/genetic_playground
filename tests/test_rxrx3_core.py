"""RxRx3-core well-level data: building, control selection and gene mapping."""

import numpy as np
import pandas as pd
import pytest

from genetic_perturbation_playground.data.rxrx3_core import (
    build_rxrx3_core,
    guide_genes,
    select_controls,
)


def tiny_metadata():
    """Two CRISPR plates and one compound well; plate 2 has no positive control."""
    rows = [
        ("gene-001_1_A01", "gene-001", 1, "A01", "G1", "G1_guide_1", "Query guides"),
        ("gene-001_1_A02", "gene-001", 1, "A02", None, "EMPTY_control", None),
        (
            "gene-001_1_A03",
            "gene-001",
            1,
            "A03",
            "PLK1",
            "PLK1_guide_1",
            "CRISPR Gene Positive Controls",
        ),
        ("gene-001_1_A04", "gene-001", 1, "A04", "SRC", "SRC_guide_1", "Intron controls"),
        ("gene-001_2_A01", "gene-001", 2, "A01", "G1", "G1_guide_1", "Query guides"),
        ("gene-001_2_A02", "gene-001", 2, "A02", None, "EMPTY_control", None),
        ("gene-001_2_A05", "gene-001", 2, "A05", "EIF3H", "EIF3H_guide_1", "Exon controls"),
        (
            "compound-001_1_A01",
            "compound-001",
            1,
            "A01",
            None,
            "Drug",
            "Query Compounds + Intron control",
        ),
    ]
    cols = [
        "well_id",
        "experiment_name",
        "plate",
        "address",
        "gene",
        "treatment",
        "well_type_label",
    ]
    return pd.DataFrame(rows, columns=cols)


def tiny_embeddings(metadata):
    values = np.arange(len(metadata) * 2, dtype=np.float32).reshape(-1, 2)
    frame = pd.DataFrame(values, columns=["feature_0", "feature_1"])
    return frame.assign(well_id=metadata.well_id.to_numpy()).iloc[::-1]  # shuffled order


def tiny_data():
    metadata = tiny_metadata()
    return build_rxrx3_core(metadata, tiny_embeddings(metadata))


def test_build_keeps_crispr_wells_with_labels_and_columns():
    data = tiny_data()
    assert data.n_obs == 7 and list(data.var_names) == ["feature_0", "feature_1"]
    assert data.obs.well_type.tolist() == [
        "treatment",
        "empty_control",
        "positive_control",
        "intron_control",
        "treatment",
        "empty_control",
        "exon_control",
    ]
    assert data.obs.batch.tolist()[:2] == ["gene-001_1", "gene-001_1"]
    assert data.obs.experiment_batch.unique().tolist() == ["gene-001"]
    np.testing.assert_array_equal(data["gene-001_1_A03"].X, [[4.0, 5.0]])  # joined by well_id


def test_build_rejects_wells_without_embeddings():
    metadata = tiny_metadata()
    with pytest.raises(ValueError, match="1 CRISPR wells have no embedding"):
        embeddings = tiny_embeddings(metadata)
        build_rxrx3_core(metadata, embeddings[embeddings.well_id != "gene-001_1_A01"])


@pytest.mark.parametrize("kinds, n_controls", [(["empty"], 2), (["empty", "intron"], 3)])
def test_select_controls_relabels_chosen_and_drops_the_rest(kinds, n_controls):
    data, dropped = select_controls(tiny_data(), kinds)
    assert dropped == []
    assert (data.obs.perturbation == "control").sum() == n_controls
    assert set(data.obs.well_type) == {"treatment"} | {f"{k}_control" for k in kinds}


def test_select_controls_drops_plates_without_chosen_controls():
    data, dropped = select_controls(tiny_data(), ["positive"])
    assert dropped == ["gene-001_2"]
    assert data.obs.batch.unique().tolist() == ["gene-001_1"]


@pytest.mark.parametrize("kinds", [[], ["negative"]])
def test_select_controls_rejects_bad_choices(kinds):
    with pytest.raises(ValueError, match="proxy_controls"):
        select_controls(tiny_data(), kinds)


def test_guide_genes_maps_treatment_guides():
    assert guide_genes(tiny_data()).to_dict() == {"G1_guide_1": "G1"}
