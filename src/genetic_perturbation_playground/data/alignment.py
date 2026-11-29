"""Batch alignment of well embeddings, fitted on control wells only."""

import anndata as ad
import numpy as np

GROUP_COLUMNS = {"plate": "batch", "experiment": "experiment_batch"}


def tvn(
    adata: ad.AnnData,
    *,
    controls: str = "empty_control",
    centre_scale: str = "plate",
    coral: str = "experiment",
    ridge: float = 0.5,
) -> ad.AnnData:
    """Align wells with typical variation normalisation (TVN).

    Every step is fitted on the control wells and applied to all wells, so
    treatment values never affect the transform.

    Parameters
    ----------
    adata : anndata.AnnData
        Dense well embeddings, with ``well_type``, ``batch`` (plate) and
        ``experiment_batch`` in ``obs``. The centred global controls must
        span all features; each group used needs at least two controls.
    controls : str, default="empty_control"
        The ``well_type`` of the wells that define typical variation.
    centre_scale : {"plate", "experiment", "none"}, default="plate"
        Group in which to centre and scale features on the group's controls.
    coral : {"experiment", "plate", "none"}, default="experiment"
        Group in which to align the controls' covariance to the overall one.
    ridge : float, default=0.5
        Added to each covariance's diagonal before taking matrix roots.

    Returns
    -------
    anndata.AnnData
        A copy with float32 aligned features; ``obs`` and ``var`` unchanged.
        All calculations use float64 and retain every feature dimension.

    Raises
    ------
    ValueError
        If an option is unknown, the global pool or a group has fewer than
        two controls, the global controls are rank-deficient, or a scaling
        axis has zero variance at float64 precision. Rank errors report
        the rank and feature count; scale errors name the group and axes.

    Notes
    -----
    1. Global: subtract the control mean, rotate onto the controls'
       principal axes, then centre and scale each axis on the controls.
    2. Per ``centre_scale`` group g: ``Z_g <- (Z_g - mean_g) / sd_g``.
    3. Per ``coral`` group g (CORAL)::

           Z_g <- Z_g (C_g + ridge I)^(-1/2) (C + ridge I)^(1/2)

       with C_g and C the control covariances of the group and of all
       controls after step 2.

    Examples
    --------
    >>> import anndata as ad, numpy as np, pandas as pd
    >>> from genetic_perturbation_playground.data.alignment import tvn
    >>> rng = np.random.default_rng(0)
    >>> obs = pd.DataFrame({
    ...     "well_type": ["empty_control"] * 3 + ["treatment"],
    ...     "batch": ["p1"] * 4, "experiment_batch": ["e1"] * 4,
    ... }, index=list("abcd"))
    >>> out = tvn(ad.AnnData(rng.normal(size=(4, 2)), obs=obs))
    >>> np.round(out.X[:3].mean(0), 6).tolist()
    [0.0, 0.0]
    """
    for name, value in {"centre_scale": centre_scale, "coral": coral}.items():
        if value != "none" and value not in GROUP_COLUMNS:
            raise ValueError(f"unknown {name} {value!r}; use plate, experiment or none")
    X = np.asarray(adata.X, dtype=np.float64)
    ctrl = (adata.obs.well_type.astype(str) == controls).to_numpy()
    if ctrl.sum() < 2:
        raise ValueError("global pool has fewer than 2 control wells")
    groups = {unit: _groups(adata, unit, ctrl) for unit in (centre_scale, coral) if unit != "none"}
    control_values = X[ctrl]
    mean = control_values.mean(0)
    _, singular, axes = np.linalg.svd(control_values - mean, full_matrices=False)
    tolerance = singular.max() * max(control_values.shape) * np.finfo(np.float64).eps
    rank = np.count_nonzero(singular > tolerance)
    if rank < adata.n_vars:
        raise ValueError(f"rank-deficient global controls: rank {rank}, {adata.n_vars} features")
    Z = (X - mean) @ axes.T
    Z = _centre_scale(Z, Z[ctrl], "global")
    if centre_scale != "none":
        for label, rows in groups[centre_scale].items():
            control_rows = rows[ctrl[rows]]
            Z[rows] = _centre_scale(Z[rows], Z[control_rows], f"{centre_scale} {label}")
    if coral != "none":
        eye = ridge * np.eye(Z.shape[1])
        target = _power(np.cov(Z[ctrl], rowvar=False) + eye, 0.5)
        for rows in groups[coral].values():
            control_rows = rows[ctrl[rows]]
            source = _power(np.cov(Z[control_rows], rowvar=False) + eye, -0.5)
            Z[rows] = Z[rows] @ source @ target
    out = adata.copy()
    out.X = Z.astype(np.float32)
    return out


def _groups(adata, unit, ctrl):
    """Return row indices per group, requiring at least two controls each."""
    groups = adata.obs.groupby(GROUP_COLUMNS[unit], observed=True).indices
    for label, rows in groups.items():
        if ctrl[rows].sum() < 2:
            raise ValueError(f"{unit} {label} has fewer than 2 control wells")
    return groups


def _centre_scale(values, controls, group):
    """Centre and scale values, rejecting constant control axes."""
    scale = controls.std(0, ddof=1)
    tolerance = np.finfo(np.float64).eps * np.maximum(1, np.abs(controls).max(0))
    constant = np.flatnonzero(scale <= tolerance)
    if constant.size:
        raise ValueError(f"zero variance in {group}, axes {constant.tolist()}")
    return (values - controls.mean(0)) / scale


def _power(matrix, exponent):
    """Symmetric matrix power through its eigen-decomposition."""
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * values**exponent) @ vectors.T
