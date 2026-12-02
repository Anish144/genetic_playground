r"""Hybrid bridge with a coefficient block per control kind.

Each environment's controls are rows ``[w, k]``: well features followed by the
kind id ``k`` in ``0, ..., K-1``. For treatment x in environment e,

    Y[x, e] = a_x + sum_k s_k(e) b_k + sum_k B_k mean_k(e) + sum_k d_k(e) c_{k,x},

where mean_k(e) is the mean of kind k's wells, and
s_k(e) = E[psi^s_k(W^k) | e] and d_k(e) = E[psi^d_k(W^k) | e] average a shared
and a deviation network over kind k's wells. Every kind has its own
coefficients b_k, B_k and c_{k,x}. The networks are separate for each kind, or
one pair applied to every kind's wells (``shared_networks=True``).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from genetic_perturbation_playground.model.proxy_unconfounded_neural import (
    NeuralHybridEmbeddingBridge,
)
from genetic_perturbation_playground.utils.neural import control_mlp


@dataclass(eq=False)
class KindBlockHybrid(NeuralHybridEmbeddingBridge):
    """Hybrid bridge with separate coefficients for each control kind.

    Takes the parameters of ``NeuralHybridEmbeddingBridge``, except that
    ``n_features_w`` is set to ``n_kinds * features_per_kind``. Controls passed
    to ``fit`` and ``predict`` carry the kind id in their last column.

    Parameters
    ----------
    n_kinds : int, default=1
        Number of control kinds K. Every environment needs wells of every kind.
    features_per_kind : int, default=32
        Output features of each kind's shared and deviation networks.
    shared_networks : bool, default=False
        False builds a shared and a deviation network for each kind. True
        builds one pair and applies it to each kind's wells separately.

    Attributes
    ----------
    psi_ : torch.nn.ModuleDict
        Networks ``shared_k`` and ``deviation_k`` for each kind, or ``shared``
        and ``deviation`` when ``shared_networks`` is True.
    control_basis_ : torch.Tensor of shape (K * J, r)
        Basis of the kinds' plate means, side by side, for the linear term.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> xs = [np.eye(2) for _ in range(4)]
    >>> ys = [rng.normal(size=(2, 3)) for _ in range(4)]
    >>> ws = [np.c_[rng.normal(size=(4, 3)), [0, 0, 1, 1]] for _ in range(4)]
    >>> model = KindBlockHybrid(n_kinds=2, features_per_kind=2, width_w=4, n_steps=1,
    ...                         cross_fit_folds=2, device="cpu").fit(xs, ys, ws)
    >>> sorted(model.psi_)
    ['deviation_0', 'deviation_1', 'shared_0', 'shared_1']
    """

    n_kinds: int = 1
    features_per_kind: int = 32
    shared_networks: bool = False

    def __post_init__(self):
        self.n_features_w = self.n_kinds * self.features_per_kind
        super().__post_init__()

    def _build_networks(self, data) -> None:
        """Create the networks and the basis of the kinds' plate means."""
        self.n_features_in_ = data.w_envs[0].shape[1]
        names = [""] if self.shared_networks else [f"_{k}" for k in range(self.n_kinds)]

        def new():
            return control_mlp(
                self.n_features_in_ - 1, self.width_w, self.depth, self.features_per_kind
            ).to(self.device)

        # As in the single-kind hybrid: shared networks on the main RNG stream,
        # deviation networks on a separate stream so cross-fitting is undisturbed.
        nets = {f"shared{n}": new() for n in names}
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(
                torch.Generator(device="cpu").manual_seed(self.seed + 1).get_state()
            )
            nets |= {f"deviation{n}": new() for n in names}
        self.psi_ = nn.ModuleDict(nets)
        means = torch.stack(
            [torch.cat([p.mean(dim=0) for p in self._split(w)]) for w in data.w_envs]
        )
        _, singular, right = torch.linalg.svd(means, full_matrices=False)
        tolerance = singular.max() * max(means.shape) * torch.finfo(means.dtype).eps
        keep = (singular > tolerance) & bool(np.isfinite(self.linear_reg))
        self.control_basis_ = right[keep].T

    def _split(self, controls: torch.Tensor) -> list[torch.Tensor]:
        """Return each kind's wells, without the kind column."""
        kind = controls[:, -1].round().long()
        parts = [controls[kind == k, :-1] for k in range(self.n_kinds)]
        if any(len(p) == 0 for p in parts):
            raise ValueError("every environment needs wells of every control kind")
        return parts

    def _network(self, role: str, k: int) -> nn.Module:
        return self.psi_[role if self.shared_networks else f"{role}_{k}"]

    def _control_embedding(self, controls: torch.Tensor) -> torch.Tensor:
        """Join shared features, projected kind means and deviations, kind by kind."""
        parts = self._split(controls)
        shared = [self._network("shared", k)(p).mean(dim=0) for k, p in enumerate(parts)]
        deviation = [self._network("deviation", k)(p).mean(dim=0) for k, p in enumerate(parts)]
        means = torch.cat([p.mean(dim=0) for p in parts])
        return torch.cat([*shared, means @ self.control_basis_, *deviation])
