"""RxRx3-core CRISPR wells with Recursion's released OpenPhenom embeddings.

One row per well (no crops). Batches are plates, ``<experiment>_<plate>``.
See docs/superpowers/specs/2026-11-28-rxrx3-core-recall-design.md.
"""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from genetic_perturbation_playground.data.data_loader import DATA_DIR

RXRX3_CORE_PATH = DATA_DIR / "rxrx3_core_openphenom.h5ad"

WELL_TYPES = {
    "Query guides": "treatment",
    "CRISPR Gene Positive Controls": "positive_control",
    "Intron controls": "intron_control",
    "Exon controls": "exon_control",
}  # blank label (EMPTY_control wells) -> "empty_control"

CONTROL_KINDS = ("positive", "empty", "intron", "exon")


def build_rxrx3_core(metadata: pd.DataFrame, embeddings: pd.DataFrame) -> ad.AnnData:
    """Join CRISPR-well metadata to their embeddings.

    Parameters
    ----------
    metadata : pandas.DataFrame
        ``metadata_rxrx3_core.csv``: one row per well, with ``well_id``,
        ``experiment_name``, ``plate``, ``address``, ``gene``, ``treatment``
        and ``well_type_label``.
    embeddings : pandas.DataFrame
        ``well_id`` plus feature columns, in any row order.

    Returns
    -------
    anndata.AnnData
        CRISPR wells (experiments ``gene-*``) in metadata order, indexed by
        ``well_id``, with float32 features and ``obs`` columns
        ``perturbation`` (guide), ``batch`` (plate), ``experiment_batch``,
        ``well_type``, ``well`` and ``gene``.

    Raises
    ------
    ValueError
        If any CRISPR well has no embedding row.
    """
    meta = metadata[metadata.experiment_name.str.startswith("gene-")]
    features = embeddings.set_index("well_id")
    missing = ~meta.well_id.isin(features.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} CRISPR wells have no embedding")
    obs = pd.DataFrame(
        {
            "perturbation": meta.treatment.astype(str).to_numpy(),
            "batch": (meta.experiment_name + "_" + meta.plate.astype(str)).to_numpy(),
            "experiment_batch": meta.experiment_name.to_numpy(),
            "well_type": meta.well_type_label.map(WELL_TYPES).fillna("empty_control").to_numpy(),
            "well": meta.address.to_numpy(),
            "gene": meta.gene.to_numpy(dtype=object),
        },
        index=pd.Index(meta.well_id.to_numpy(dtype=object), dtype=object, name="well_id"),
    )
    # Object-backed categoricals: pandas may infer Arrow strings, which h5ad cannot write.
    for column in obs.columns:
        values = obs[column].to_numpy(dtype=object)
        categories = pd.Index(sorted({v for v in values if isinstance(v, str)}), dtype=object)
        obs[column] = pd.Categorical(values, categories=categories)
    X = features.loc[meta.well_id].to_numpy(dtype=np.float32)
    var = pd.DataFrame(index=pd.Index(features.columns.to_numpy(dtype=object), dtype=object))
    return ad.AnnData(X, obs=obs, var=var)


def load_rxrx3_core(path: Path = RXRX3_CORE_PATH) -> ad.AnnData:
    """Read the built RxRx3-core AnnData and print its size.

    Parameters
    ----------
    path : pathlib.Path, default=RXRX3_CORE_PATH
        File written by ``scripts/rxrx3_core/build.py``.

    Returns
    -------
    anndata.AnnData
        Wells by features, as ``build_rxrx3_core`` returns them.
    """
    adata = ad.read_h5ad(path)
    guides = adata.obs.perturbation[adata.obs.well_type == "treatment"].nunique()
    print(f"Loaded {path}")
    print(f"  {adata.n_obs:,} wells  ×  {adata.n_vars:,} features  |  {guides:,} guides")
    print(f"  wells by type: {adata.obs.well_type.value_counts().to_dict()}")
    return adata


def select_controls(adata: ad.AnnData, kinds: list[str]) -> tuple[ad.AnnData, list[str]]:
    """Make the chosen control wells the proxy controls.

    Parameters
    ----------
    adata : anndata.AnnData
        Wells from ``build_rxrx3_core``, possibly aligned.
    kinds : list of str
        Non-empty subset of ``"positive"``, ``"empty"``, ``"intron"`` and
        ``"exon"`` (the ``proxy_controls`` setting).

    Returns
    -------
    result : tuple of (anndata.AnnData, list of str)
        ``(data, dropped)``. ``data`` is a copy holding the treatment wells and
        the chosen control wells, relabelled with perturbation ``"control"``.
        Control wells of other kinds are dropped, as are plates without any
        chosen control; ``dropped`` lists those plates, sorted.

    Raises
    ------
    ValueError
        If ``kinds`` is empty or names an unknown kind.
    """
    unknown = sorted(set(kinds) - set(CONTROL_KINDS))
    if not kinds or unknown:
        raise ValueError(
            f"proxy_controls must be a non-empty subset of {CONTROL_KINDS}; got {kinds}"
        )
    well_type = adata.obs.well_type.astype(str)
    chosen = well_type.isin([f"{kind}_control" for kind in kinds]).to_numpy()
    batch = adata.obs.batch.astype(str).to_numpy()
    covered = np.isin(batch, batch[chosen])
    dropped = sorted(set(batch[~covered]))
    keep = (chosen | well_type.eq("treatment").to_numpy()) & covered
    data = adata[keep].copy()
    data.obs["perturbation"] = np.where(chosen[keep], "control", data.obs.perturbation.astype(str))
    return data, dropped


def guide_genes(adata: ad.AnnData) -> pd.Series:
    """Map each treatment guide to its target gene.

    Parameters
    ----------
    adata : anndata.AnnData
        Wells with ``perturbation``, ``well_type`` and ``gene`` in ``obs``.

    Returns
    -------
    pandas.Series
        Gene symbol (possibly missing) indexed by guide, sorted by guide.
    """
    obs = adata.obs[adata.obs.well_type.astype(str).eq("treatment")]
    pairs = obs[["perturbation", "gene"]].astype(object).drop_duplicates("perturbation")
    return pairs.set_index("perturbation").gene.sort_index().rename_axis(None)
