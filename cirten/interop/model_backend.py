r"""Stateful bias-sweep ``ModelBackend`` protocol adapter backed by ``cirten``."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np

from ..dmrg import dmrg
from ..ed import exact_diag
from ..mpo import MPO
from ..results import SpectrumResult, StateResult

__all__ = ["CirtenModelBackend", "as_model_backend"]


class CirtenModelBackend:
    r"""Stateful adapter exposing a duck-typed ``ModelBackend`` parameter-sweep interface.

    Exposes ``subsystem_dims``, ``dimension``, ``apply_bias(bias)``, ``eigenvals(n)``,
    ``eigensys(evals_count)``, ``spectrum(n)``, and ``copy()`` with automatic spectrum
    caching so ``cirten`` DMRG and ED solvers plug directly into parameter-sweep and
    mode-assignment workflows.

    Parameters
    ----------
    mpo_or_factory : MPO or Callable[[dict[str, float]], MPO]
        Either a static :class:`MPO` or a factory ``factory(bias) -> MPO`` rebuilt whenever
        ``apply_bias`` updates bias parameters.
    initial_bias : Mapping[str, float] or None, optional
        Initial bias dictionary (e.g., ``{'flux_1': 0.5}``).
    method : {'dmrg', 'ed'}, optional
        Underlying eigensolver (default ``'dmrg'``).
    solver_kwargs : Mapping[str, Any] or None, optional
        Additional keyword arguments forwarded to :func:`cirten.dmrg` or :func:`cirten.exact_diag`
        (must not contain ``'n_states'``).
    max_dense_dim : int, optional
        Safety cap on dense eigenvector assembly in :meth:`eigensys` (default ``65536``).
    """

    def __init__(
        self,
        mpo_or_factory: MPO | Callable[[dict[str, float]], MPO],
        *,
        initial_bias: Mapping[str, float] | None = None,
        method: Literal["dmrg", "ed"] = "dmrg",
        solver_kwargs: Mapping[str, Any] | None = None,
        max_dense_dim: int = 65536,
    ) -> None:
        if method not in ("dmrg", "ed"):
            raise ValueError(f"Unknown method {method!r}; expected 'dmrg' or 'ed'")
        kwargs_copy = dict(solver_kwargs or {})
        if "n_states" in kwargs_copy:
            raise ValueError(
                "Do not pass 'n_states' inside solver_kwargs; it is supplied by eigenvals/eigensys"
            )
        self._mpo_or_factory = mpo_or_factory
        self._bias: dict[str, float] = {k: float(v) for k, v in (initial_bias or {}).items()}
        self._method: Literal["dmrg", "ed"] = method
        self._solver_kwargs: dict[str, Any] = kwargs_copy
        self._max_dense_dim = int(max_dense_dim)
        self._cached_mpo: MPO | None = mpo_or_factory if isinstance(mpo_or_factory, MPO) else None
        self._cached_spec: SpectrumResult | None = None
        self._cached_n: int = 0

    def _current_mpo(self) -> MPO:
        if self._cached_mpo is None:
            if isinstance(self._mpo_or_factory, MPO):
                self._cached_mpo = self._mpo_or_factory
            else:
                self._cached_mpo = self._mpo_or_factory(dict(self._bias))
        return self._cached_mpo

    @property
    def bias(self) -> dict[str, float]:
        """Copy of the current bias-point dictionary."""
        return dict(self._bias)

    @property
    def subsystem_dims(self) -> tuple[int, ...]:
        """Truncated local dimensions of all subsystems."""
        return self._current_mpo().dims

    @property
    def dimension(self) -> int:
        """Total composite Hilbert-space dimension."""
        return math.prod(self.subsystem_dims)

    def apply_bias(self, bias: Mapping[str, float]) -> None:
        """Update bias parameters and invalidate cached MPO and spectrum."""
        if isinstance(self._mpo_or_factory, MPO) and len(bias) > 0:
            raise ValueError(
                "apply_bias cannot update a static MPO; pass a callable mpo_factory(bias) -> MPO"
            )
        self._bias.update({k: float(v) for k, v in bias.items()})
        if not isinstance(self._mpo_or_factory, MPO):
            self._cached_mpo = None
        self._cached_spec = None
        self._cached_n = 0

    def spectrum(self, n: int) -> SpectrumResult:
        """Return a cached :class:`SpectrumResult` containing at least the lowest ``n`` eigenstates."""
        n_req = int(n)
        if n_req < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        dim = self.dimension
        if n_req > dim:
            raise ValueError(f"Requested n={n_req} states exceeds total Hilbert dimension {dim}")
        if self._cached_spec is not None and self._cached_n >= n_req:
            return self._cached_spec

        h = self._current_mpo()
        if self._method == "ed":
            spec = exact_diag(h, n_states=n_req, **self._solver_kwargs)
        else:
            res = dmrg(h, n_states=n_req, **self._solver_kwargs)
            if isinstance(res, StateResult):
                spec = SpectrumResult(
                    states=[res],
                    energies=np.array([res.energy], dtype=np.float64),
                    energies_shifted=np.array([res.energy_shifted], dtype=np.float64),
                    excitation_energies=np.array([0.0], dtype=np.float64),
                    variances=np.array([res.variance], dtype=np.float64),
                    method="dmrg",
                    info=dict(res.info),
                )
            else:
                spec = res

        # Orthogonality check: verify returned eigenstates are mutually distinct & orthogonal.
        for i in range(spec.n_states):
            for j in range(i + 1, spec.n_states):
                ov = float(abs(spec.states[i].psi.overlap(spec.states[j].psi)))
                if ov > 1e-4:
                    warnings.warn(
                        f"CirtenModelBackend detected non-orthogonal eigenstates ({i}, {j}) with "
                        f"|<psi_i|psi_j>|={ov:.3e}; consider increasing max_bond_dim or multitarget=True.",
                        UserWarning,
                        stacklevel=2,
                    )

        self._cached_spec = spec
        self._cached_n = n_req
        return spec

    def eigenvals(self, n: int) -> np.ndarray:
        """Return the ``n`` lowest eigenenergies in Hamiltonian units (e.g., GHz)."""
        spec = self.spectrum(n)
        return np.asarray(spec.energies[: int(n)], dtype=np.float64).copy()

    def eigensys(self, evals_count: int) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(evals, evecs)`` matching ``ModelBackend.eigensys`` for small composite spaces."""
        dim = self.dimension
        if dim > self._max_dense_dim:
            raise ValueError(
                f"Composite Hilbert dimension {dim} exceeds max_dense_dim={self._max_dense_dim}; "
                "use backend.spectrum(n) for MPS eigenstates at large system size"
            )
        spec = self.spectrum(evals_count)
        k = int(evals_count)
        evals = np.asarray(spec.energies[:k], dtype=np.float64).copy()
        evecs = np.column_stack([st.psi.to_statevector() for st in spec.states[:k]]).astype(
            np.complex128
        )
        return evals, evecs

    def copy(self) -> CirtenModelBackend:
        """Return an independent copy with its own bias dictionary and empty spectrum cache."""
        return CirtenModelBackend(
            self._mpo_or_factory,
            initial_bias=dict(self._bias),
            method=self._method,
            solver_kwargs=dict(self._solver_kwargs),
            max_dense_dim=self._max_dense_dim,
        )


def as_model_backend(
    mpo_or_factory: MPO | Callable[[dict[str, float]], MPO],
    *,
    initial_bias: Mapping[str, float] | None = None,
    method: Literal["dmrg", "ed"] = "dmrg",
    solver_kwargs: Mapping[str, Any] | None = None,
    max_dense_dim: int = 65536,
) -> CirtenModelBackend:
    r"""Wrap a ``cirten`` :class:`MPO` (or bias-dependent factory) in a stateful sweep adapter.

    The returned adapter implements a lightweight duck-typed parameter-sweep interface
    (``subsystem_dims``, ``dimension``, ``apply_bias(bias)``, ``eigenvals(n)``,
    ``eigensys(evals_count)``, ``spectrum(n)``, and ``copy()``) with automatic caching.

    Parameters
    ----------
    mpo_or_factory : MPO or Callable[[dict[str, float]], MPO]
        Static :class:`MPO` or callable constructing an :class:`MPO` from a bias dict.
    initial_bias : Mapping[str, float] or None, optional
        Initial bias-point dictionary.
    method : {'dmrg', 'ed'}, optional
        Eigensolver backend (default ``'dmrg'``).
    solver_kwargs : Mapping[str, Any] or None, optional
        Extra solver keyword arguments (e.g., ``max_bond_dim=64, multitarget=True``).
    max_dense_dim : int, optional
        Safety cap for dense eigenvector assembly in ``eigensys``.

    Returns
    -------
    CirtenModelBackend
        Stateful duck-typed model backend for parameter-sweep and mode-assignment workflows.
    """
    return CirtenModelBackend(
        mpo_or_factory,
        initial_bias=initial_bias,
        method=method,
        solver_kwargs=solver_kwargs,
        max_dense_dim=max_dense_dim,
    )
