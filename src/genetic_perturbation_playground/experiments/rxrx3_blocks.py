r"""Known-relationship recall on RxRx3-core with one proxy block per control kind.

Every well is aligned on the empty (negative) controls and measured from their
mean c, so profiles are Y - c. Guide x on plate e is modelled as

    Y[x, e] = a_x + sum_k f_k(W^k on plate e),

with one block per control kind k, fitted by ridge (linear models) or by the
per-kind hybrid bridge (neural). Settings are chosen by held-out prediction
error on each guide's hidden plates, never by recall. A guide's profile is its
prediction averaged over all plates. Spec:
docs/superpowers/specs/2026-12-01-rxrx3-block-proxy-recall-design.md
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from genetic_perturbation_playground.data.alignment import tvn
from genetic_perturbation_playground.experiments.rxrx1_recall import (
    gene_profiles,
    known_pairs,
    recall_table,
)
from genetic_perturbation_playground.model.kind_block_bridge import KindBlockHybrid

REQUIRED_KINDS = ["positive", "intron", "exon"]  # plates must have all three
LINEAR_REGS = [1e-4, 1e-3, 1e-2, 1e-1]
LINEAR_MODELS = ["shift", "diagonal", "full"]
NEURAL_FIXED = dict(
    depth=1, lr=1e-3, weight_decay=1e-2, linear_reg=1e-2, intercept_reg=1e-8, cross_fit_folds=5
)


@dataclass
class BlockData:
    """Guide-plate targets and per-kind control inputs on the kept plates.

    Attributes
    ----------
    Y : ndarray of shape (P, J)
        Mean of each guide-plate pair's treatment wells.
    n : ndarray of shape (P,)
        Wells behind each pair.
    gi, ei : ndarray of shape (P,)
        Guide and plate index of each pair.
    labels : ndarray of shape (G,)
        Guide names, sorted.
    plates : ndarray of shape (D,)
        Plate names, sorted.
    kinds : list of str
        Control kinds used as proxies, in block order.
    means : list of ndarray of shape (D, J)
        Plate mean of each kind's wells, in ``kinds`` order.
    wells : list of ndarray of shape (m_e, J + 1)
        Each plate's control wells, with the kind's index in ``kinds`` last.
    """

    Y: np.ndarray
    n: np.ndarray
    gi: np.ndarray
    ei: np.ndarray
    labels: np.ndarray
    plates: np.ndarray
    kinds: list[str]
    means: list[np.ndarray]
    wells: list[np.ndarray]


def proxy_kinds(alignment: str, proxies: str) -> list[str]:
    """Return the proxy kinds in block order.

    Under TVN every plate's empty wells average to zero, so they are dropped.
    """
    if proxies == "positive":
        return ["positive"]
    if proxies != "all_kinds":
        raise ValueError(f"proxies must be 'positive' or 'all_kinds'; got {proxies!r}")
    return REQUIRED_KINDS if alignment == "tvn" else ["empty", *REQUIRED_KINDS]


def align(adata: ad.AnnData, alignment: str) -> np.ndarray:
    """Align every well on the empty controls and subtract their mean.

    Parameters
    ----------
    adata : anndata.AnnData
        Wells with ``well_type`` and ``batch`` in ``obs``.
    alignment : {"tvn", "whiten"}
        ``"tvn"`` applies the repository's ``tvn`` (EFAAR, batches = plates).
        ``"whiten"`` maps X to (X - c) Sigma^{-1/2}, with c and Sigma the mean
        and covariance of all empty wells.

    Returns
    -------
    X : ndarray of shape (n_wells, J)
        Aligned wells minus the mean of the aligned empty wells, in float64.
    """
    if alignment not in ("tvn", "whiten"):
        raise ValueError(f"alignment must be 'tvn' or 'whiten'; got {alignment!r}")
    X = np.asarray(tvn(adata).X if alignment == "tvn" else adata.X, dtype=np.float64)
    empty = X[adata.obs.well_type.astype(str).to_numpy() == "empty_control"]
    X = X - empty.mean(0)
    if alignment == "whiten":
        vals, vecs = np.linalg.eigh(np.cov(empty, rowvar=False))
        X = X @ ((vecs / np.sqrt(vals)) @ vecs.T)
    return X


def prepare(
    adata: ad.AnnData, alignment: str, proxies: str, n_plates: int | None = None
) -> BlockData:
    """Align the wells and build targets and proxy blocks.

    Keeps the plates with positive, intron and exon wells, sorted by name.

    Parameters
    ----------
    adata : anndata.AnnData
        Wells with ``well_type``, ``batch`` and ``perturbation`` in ``obs``.
    alignment : {"tvn", "whiten"}
        See ``align``.
    proxies : {"positive", "all_kinds"}
        See ``proxy_kinds``.
    n_plates : int or None, default=None
        Keep only the first plates, for a quick check.

    Returns
    -------
    BlockData

    Raises
    ------
    ValueError
        If a kept plate has no wells of a proxy kind; the message names both.
    """
    X = align(adata, alignment)
    well_type = adata.obs.well_type.astype(str).to_numpy()
    batch = adata.obs.batch.astype(str).to_numpy()
    guide = adata.obs.perturbation.astype(str).to_numpy()
    has = pd.DataFrame(
        {k: pd.Series(well_type == f"{k}_control").groupby(batch).any() for k in REQUIRED_KINDS}
    )
    plates = np.array(sorted(has.index[has.all(axis=1)]))[:n_plates]
    keep = np.isin(batch, plates)
    kinds = proxy_kinds(alignment, proxies)
    for kind in kinds:
        missing = sorted(set(plates) - set(batch[keep & (well_type == f"{kind}_control")]))
        if missing:
            raise ValueError(f"plate {missing[0]} has no {kind} wells")

    means = []
    for kind in kinds:
        rows = keep & (well_type == f"{kind}_control")
        means.append(pd.DataFrame(X[rows]).groupby(batch[rows]).mean().loc[plates].to_numpy())
    control = keep & np.isin(well_type, [f"{k}_control" for k in kinds])
    kind_id = (
        pd.Series(well_type[control])
        .map({f"{k}_control": i for i, k in enumerate(kinds)})
        .to_numpy(float)
    )
    by_plate = pd.Series(np.arange(control.sum())).groupby(batch[control]).indices
    with_kind = np.c_[X[control], kind_id]
    wells = [with_kind[by_plate[p]] for p in plates]

    treated = keep & (well_type == "treatment")
    pairs = pd.DataFrame(X[treated]).groupby([guide[treated], batch[treated]])
    Y = pairs.mean()
    labels, gi = np.unique(Y.index.get_level_values(0).to_numpy(), return_inverse=True)
    plate_index = {p: i for i, p in enumerate(plates)}
    ei = np.array([plate_index[p] for p in Y.index.get_level_values(1)])
    n = pairs.size().loc[Y.index].to_numpy().astype(float)
    return BlockData(Y.to_numpy(), n, gi, ei, labels, plates, kinds, means, wells)


def guide_folds(gi: np.ndarray, n_guides: int, seed: int, n_folds: int = 3) -> np.ndarray:
    """Deal each guide's pairs into folds at random, as evenly as possible."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(gi), int)
    for g in range(n_guides):
        rows = np.flatnonzero(gi == g)
        folds[rows] = rng.permutation(len(rows)) % n_folds
    return folds


def _guide_mean(A: np.ndarray, gi: np.ndarray, mask: np.ndarray, n_guides: int) -> np.ndarray:
    """Mean of the rows A[mask] for each guide; guides without rows get 0."""
    sums = np.zeros((n_guides, A.shape[1]))
    np.add.at(sums, gi[mask], A[mask])
    return sums / np.maximum(np.bincount(gi[mask], minlength=n_guides), 1)[:, None]


def heldout_guide_error(
    pred: np.ndarray, Y: np.ndarray, gi: np.ndarray, mask: np.ndarray, n_guides: int
) -> float:
    """Mean squared error between each guide's average prediction and observation.

    Averages over the rows in ``mask``, guide by guide; guides with no row in
    ``mask`` are left out.
    """
    counts = np.bincount(gi[mask], minlength=n_guides)
    gap = _guide_mean(pred, gi, mask, n_guides) - _guide_mean(Y, gi, mask, n_guides)
    return float((gap[counts > 0] ** 2).mean())


def fit_linear(
    data: BlockData, model: str, lam: float, mask: np.ndarray
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Fit Y = a_x + sum_k B_k W^k_e on the pairs in ``mask``.

    Parameters
    ----------
    data : BlockData
    model : {"shift", "diagonal", "full"}
        ``"shift"`` fixes B_k = I / K on the raw plate means. ``"diagonal"``
        fits one coefficient per block and feature; ``"full"`` fits one matrix
        from all blocks to all features. Both scale each block column by its
        standard deviation over plates and leave ``a`` unpenalised.
    lam : float
        Ridge penalty, multiplied by the number of fitted pairs. Unused by shift.
    mask : ndarray of bool of shape (P,)
        Pairs to fit on.

    Returns
    -------
    result : tuple of (ndarray, callable)
        ``(a, plate_effect)``, where ``a`` has shape (G, J) and
        ``plate_effect(plates)`` returns the fitted effect of those plates,
        of shape (len(plates), J).
    """
    G = len(data.labels)
    Y, gi, ei = data.Y, data.gi, data.ei
    a_obs = _guide_mean(Y, gi, mask, G)
    if model == "shift":
        Z = np.mean(data.means, axis=0)
        return a_obs - _guide_mean(Z[ei], gi, mask, G), lambda rows: Z[rows]
    scaled = [b / (b.std(0) + 1e-12) for b in data.means]
    by_pair = [f[ei] for f in scaled]
    within = [z - _guide_mean(z, gi, mask, G)[gi] for z in by_pair]
    target = Y - a_obs[gi]
    if model == "diagonal":
        A = np.stack([z[mask] for z in within], axis=2)
        gram = np.einsum("pjk,pjl->jkl", A, A) + lam * mask.sum() * np.eye(A.shape[2])
        coef = np.linalg.solve(gram, np.einsum("pjk,pj->jk", A, target[mask])[..., None])[..., 0]
        F = np.stack(scaled, axis=2)
        a = a_obs - np.einsum(
            "gjk,jk->gj", np.stack([_guide_mean(z, gi, mask, G) for z in by_pair], axis=2), coef
        )
        return a, lambda rows: np.einsum("rjk,jk->rj", F[rows], coef)
    if model != "full":
        raise ValueError(f"model must be one of {LINEAR_MODELS}; got {model!r}")
    Z = np.concatenate([z[mask] for z in within], axis=1)
    B = np.linalg.solve(Z.T @ Z + lam * mask.sum() * np.eye(Z.shape[1]), Z.T @ target[mask])
    F = np.concatenate(scaled, axis=1)
    a = a_obs - np.concatenate([_guide_mean(z, gi, mask, G) for z in by_pair], axis=1) @ B
    return a, lambda rows: F[rows] @ B


def linear_heldout_error(data: BlockData, model: str, lam: float, folds: np.ndarray) -> float:
    """Average ``heldout_guide_error`` over folds, fitting without each in turn."""
    errors = []
    for f in np.unique(folds):
        a, effect = fit_linear(data, model, lam, folds != f)
        pred = a[data.gi] + effect(data.ei)
        errors.append(heldout_guide_error(pred, data.Y, data.gi, folds == f, len(data.labels)))
    return float(np.mean(errors))


def tune_linear(data: BlockData, seed: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Choose each linear model's penalty by held-out error, then refit and average.

    Returns
    -------
    result : tuple of (pandas.DataFrame, dict of str to ndarray)
        ``(tuning, profiles)``: one tuning row per model and penalty, with
        columns ``model``, ``lambda``, ``heldout_error`` and ``chosen``; and
        each model's profile, the prediction averaged over all plates, of
        shape (G, J).
    """
    folds = guide_folds(data.gi, len(data.labels), seed)
    rows, profiles = [], {}
    everything = np.ones(len(data.Y), bool)
    for model in LINEAR_MODELS:
        regs = [0.0] if model == "shift" else LINEAR_REGS
        errors = [linear_heldout_error(data, model, lam, folds) for lam in regs]
        best = int(np.argmin(errors))
        rows += [
            dict(model=model, **{"lambda": lam}, heldout_error=err, chosen=i == best)
            for i, (lam, err) in enumerate(zip(regs, errors, strict=False))
        ]
        a, effect = fit_linear(data, model, regs[best], everything)
        profiles[model] = a + effect(np.arange(len(data.plates))).mean(0)
    return pd.DataFrame(rows), profiles


def observed_profile(data: BlockData) -> np.ndarray:
    """Each guide's mean over the plates it was measured on, of shape (G, J)."""
    return _guide_mean(data.Y, data.gi, np.ones(len(data.Y), bool), len(data.labels))


def _auc(score: np.ndarray, known: np.ndarray) -> float:
    """Probability that a known pair outranks an unknown one."""
    ranks = rankdata(score)
    n_known, n_other = known.sum(), (~known).sum()
    return float((ranks[known].sum() - n_known * (n_known + 1) / 2) / (n_known * n_other))


def score(
    profile: np.ndarray, labels: np.ndarray, genes: pd.Series, databases: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Score guide profiles by known-relationship recall and AUC.

    Parameters
    ----------
    profile : ndarray of shape (G, J)
        One profile per guide, in ``labels`` order; averaged into genes, not centred.
    labels : ndarray of shape (G,)
        Guide names.
    genes : pandas.Series
        Gene symbol indexed by guide, as from ``gene_mapping``.
    databases : dict of str to pandas.DataFrame
        Known pairs by database, one gene in each of the first two columns.

    Returns
    -------
    pandas.DataFrame
        One row per database, with columns ``db``, ``recall`` (5% tails of
        cosine) and ``auc`` (on absolute cosine).
    """
    frame = pd.DataFrame(profile, index=labels)
    recall = (
        recall_table({"e": frame}, genes, databases, 0.05, centre=False)
        .set_index("database")
        .recall
    )
    genes_profile, _ = gene_profiles(frame, genes, centre=False)
    unit = genes_profile.to_numpy() / np.linalg.norm(
        genes_profile.to_numpy(), axis=1, keepdims=True
    )
    upper = np.triu_indices(len(unit), 1)
    cosine = np.abs((unit @ unit.T)[upper])
    names = genes_profile.index.to_numpy()
    pair_ids = pd.MultiIndex.from_arrays([names[upper[0]], names[upper[1]]])
    return pd.DataFrame(
        [
            dict(
                db=db,
                recall=recall[db],
                auc=_auc(cosine, pair_ids.isin(list(known_pairs(t, genes_profile.index)))),
            )
            for db, t in databases.items()
        ]
    )


def neural_candidates(proxies: str) -> list[dict]:
    """Return the bridge settings to try: the default, then 12 random draws.

    ``all_kinds`` uses 8 or 16 features per kind, because larger models ran
    out of memory on an 80 GB GPU.
    """
    features = [16, 32, 64] if proxies == "positive" else [8, 16]
    space = {
        "deviation_reg": [1e-3, 1e-2, 1e-1],
        "reg": [1e-4, 1e-3],
        "width_w": [64, 128, 256],
        "features_per_kind": features,
    }
    default = {
        "deviation_reg": 1e-2,
        "reg": 1e-3,
        "width_w": 128,
        "features_per_kind": 32 if proxies == "positive" else 16,
    }
    others = [dict(zip(space, v, strict=False)) for v in itertools.product(*space.values())]
    others = [c for c in others if c != default]
    draws = np.random.default_rng(1).choice(len(others), min(12, len(others)), replace=False)
    return [default] + [others[i] for i in draws]


def tune_neural(
    data: BlockData,
    shared_networks: bool,
    device: str,
    seed: int = 0,
    candidates: list[dict] | None = None,
    checkpoints: tuple[int, ...] = (5, 20, 40, 100),
) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """Choose bridge settings by held-out error, then refit and average.

    Each guide's fold-0 pairs are held out (folds from ``guide_folds`` with
    ``seed``). Every candidate is trained once, and scored at each checkpoint
    with ``heldout_guide_error``. The best candidate and step count are
    refitted on all pairs.

    Parameters
    ----------
    data : BlockData
    shared_networks : bool
        Passed to ``KindBlockHybrid``.
    device : str
        Torch device, such as ``"cuda"`` or ``"cpu"``.
    seed : int, default=0
        Seeds the folds and the networks.
    candidates : list of dict or None, default=None
        Settings to try; None uses ``neural_candidates`` for the data's kinds.
    checkpoints : tuple of int, default=(5, 20, 40, 100)
        Training steps at which to score.

    Returns
    -------
    result : tuple of (pandas.DataFrame, dict, ndarray)
        ``(tuning, best, profile)``: one row per candidate and checkpoint
        with its settings, ``steps`` and ``heldout_error``; the best row; and
        the refitted prediction averaged over all plates, of shape (G, J).
    """
    if candidates is None:
        candidates = neural_candidates("positive" if data.kinds == ["positive"] else "all_kinds")
    G, D = len(data.labels), len(data.plates)
    eye = np.eye(G, dtype=np.float32)
    held = guide_folds(data.gi, G, seed) == 0
    fixed = dict(
        NEURAL_FIXED,
        n_kinds=len(data.kinds),
        shared_networks=shared_networks,
        seed=seed,
        device=device,
    )

    def environments(mask):
        rows = [np.flatnonzero(mask & (data.ei == d)) for d in range(D)]
        return [eye[data.gi[r]] for r in rows], [data.Y[r] for r in rows], [data.n[r] for r in rows]

    def heldout_error(model):
        pred = np.zeros_like(data.Y)
        for d in np.unique(data.ei[held]):
            rows = np.flatnonzero(held & (data.ei == d))
            with torch.no_grad():
                pred[rows] = np.asarray(model.predict(eye[data.gi[rows]], data.wells[d]))
        return heldout_guide_error(pred, data.Y, data.gi, held, G)

    xs, ys, counts = environments(~held)
    rows = []
    for candidate in candidates:
        model = KindBlockHybrid(**fixed, **candidate, n_steps=max(checkpoints))

        def record(step, model=model, candidate=candidate):
            rows.append({**candidate, "steps": step, "heldout_error": heldout_error(model)})

        model.fit(xs, ys, data.wells, counts, set(checkpoints), record)
    table = pd.DataFrame(rows)
    best = table.loc[table.heldout_error.idxmin()].to_dict()

    chosen = {k: best[k] for k in candidates[0]}
    chosen["width_w"], chosen["features_per_kind"] = (
        int(chosen["width_w"]),
        int(chosen["features_per_kind"]),
    )
    xs, ys, counts = environments(np.ones(len(data.Y), bool))
    model = KindBlockHybrid(**fixed, **chosen, n_steps=int(best["steps"])).fit(
        xs, ys, data.wells, counts
    )
    with torch.no_grad():
        profile = np.asarray(model.predict_mixture(eye, data.wells, np.full(D, 1.0 / D)))
    return table, best, profile
