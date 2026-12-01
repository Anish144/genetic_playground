"""Control-based TVN, ported from Recursion's EFAAR implementation.

Source: https://github.com/recursionpharma/EFAAR_benchmarking
Apache-2.0; see LICENSES/EFAAR-Apache-2.0.txt. Adaptations: AnnData wrapper,
input checks, configurable ridge and one shared target matrix-root calculation.
"""

import anndata as ad
import numpy as np
from scipy.linalg import fractional_matrix_power
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def tvn(
    adata: ad.AnnData,
    *,
    controls: str = "empty_control",
    batch_col: str | None = "batch",
    ridge: float = 0.5,
) -> ad.AnnData:
    """Align all wells with Recursion's typical variation normalisation.

    Fit each transform on control wells and apply it to every well,
    including treatment and proxy-control wells.

    Parameters
    ----------
    adata : anndata.AnnData
        Dense well embeddings with ``well_type`` and, when requested,
        ``batch_col`` in ``obs``. Centred global controls must span all
        features; each batch needs at least two controls.
    controls : str, default="empty_control"
        The ``well_type`` used to fit the transforms.
    batch_col : str or None, default="batch"
        Model batch labels in ``obs``. Use the same column for centring,
        scaling and CORAL: plate labels give plate-level alignment.
        None gives global control whitening without batch alignment.
    ridge : float, default=0.5
        Positive, finite value added to both CORAL covariance diagonals.
        Recursion fixes this value to 0.5.

    Returns
    -------
    anndata.AnnData
        A copy with float32 aligned features and unchanged metadata.
        Calculations use float64 and retain every feature dimension.

    Raises
    ------
    ValueError
        If ridge is invalid, batch labels are missing, a required control
        pool has fewer than two wells, or global controls lack full rank.

    Notes
    -----
    Standardise raw features on pooled controls, then fit PCA on those
    controls. Centre and scale the PCA scores on each batch's controls
    (globally when ``batch_col=None``). With batches, apply CORAL::

        Z_b <- Z_b (C_b + ridge I)^(-1/2) (C_target + ridge I)^(1/2)

    Both covariances are computed after batch scaling; the pooled target
    covariance need not be identity. Scaling uses population standard
    deviations; covariance uses the sample estimator. StandardScaler
    handles constant batch coordinates by using a scale of one.

    Examples
    --------
    >>> import anndata as ad, numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> obs = pd.DataFrame({
    ...     "well_type": ["empty_control"] * 3 + ["treatment"],
    ...     "batch": ["p1"] * 4,
    ... }, index=list("abcd"))
    >>> out = tvn(ad.AnnData(rng.normal(size=(4, 2)), obs=obs))
    >>> np.allclose(out.X[:3].mean(0), 0, atol=1e-6)
    True
    """
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive and finite")
    X = np.asarray(adata.X, dtype=np.float64)
    ctrl = adata.obs.well_type.eq(controls).to_numpy()
    if ctrl.sum() < 2:
        raise ValueError("global pool has fewer than 2 control wells")
    if batch_col is not None:
        if batch_col not in adata.obs:
            raise ValueError(f"missing batch column {batch_col!r}")
        if adata.obs[batch_col].isna().any():
            raise ValueError(f"missing batch labels in {batch_col!r}")
        for label, rows in adata.obs.groupby(batch_col, observed=True).indices.items():
            if ctrl[rows].sum() < 2:
                raise ValueError(f"{batch_col} {label} has fewer than 2 control wells")
    control_values = X[ctrl]
    rank = np.linalg.matrix_rank(control_values - control_values.mean(0))
    if rank < adata.n_vars:
        raise ValueError(f"rank-deficient global controls: rank {rank}, {adata.n_vars} features")
    out = adata.copy()
    out.X = _tvn_on_controls(X, adata.obs, "well_type", controls, batch_col, ridge).astype(
        np.float32
    )
    return out


def _centerscale_on_controls(embeddings, metadata, pert_col, control_key, batch_col=None):
    """Fit StandardScaler on controls globally or within each batch."""
    embeddings = embeddings.copy()
    if batch_col is not None:
        for batch in metadata[batch_col].unique():
            batch_ind = metadata[batch_col] == batch
            batch_control_ind = batch_ind & (metadata[pert_col] == control_key)
            embeddings[batch_ind] = (
                StandardScaler().fit(embeddings[batch_control_ind]).transform(embeddings[batch_ind])
            )
        return embeddings
    control_ind = metadata[pert_col] == control_key
    return StandardScaler().fit(embeddings[control_ind]).transform(embeddings)


def _tvn_on_controls(embeddings, metadata, pert_col, control_key, batch_col=None, ridge=0.5):
    """Apply the upstream TVN recipe, reusing the pooled covariance root."""
    embeddings = embeddings.copy()
    embeddings = _centerscale_on_controls(embeddings, metadata, pert_col, control_key)
    ctrl_ind = metadata[pert_col] == control_key
    embeddings = PCA().fit(embeddings[ctrl_ind]).transform(embeddings)
    embeddings = _centerscale_on_controls(embeddings, metadata, pert_col, control_key, batch_col)
    if batch_col is not None:
        eye = ridge * np.eye(embeddings.shape[1])
        target_cov = np.cov(embeddings[ctrl_ind], rowvar=False, ddof=1) + eye
        target_root = fractional_matrix_power(target_cov, 0.5)
        for batch in metadata[batch_col].unique():
            batch_ind = metadata[batch_col] == batch
            batch_control_ind = batch_ind & ctrl_ind
            source_cov = np.cov(embeddings[batch_control_ind], rowvar=False, ddof=1) + eye
            embeddings[batch_ind] = embeddings[batch_ind] @ fractional_matrix_power(
                source_cov, -0.5
            )
            embeddings[batch_ind] = embeddings[batch_ind] @ target_root
    return embeddings
