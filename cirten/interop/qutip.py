r"""Lazy QuTiP 5 interoperability converting between ``qutip.Qobj`` and ``cirten`` ``MPS``/``MPO``."""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .._mpo_build import dense_operator_to_mpo_tensors
from ..mpo import MPO
from ..mps import MPS
from ..results import StateResult
from ..site import Site

__all__ = ["from_qutip", "to_qutip"]


def _import_qutip() -> Any:
    """Lazily import ``qutip`` with an actionable installation message."""
    try:
        qt: Any = importlib.import_module("qutip")
    except ImportError as exc:
        raise ImportError(
            "qutip is required for cirten.interop.to_qutip/from_qutip; "
            "install with `pip install cirten[cqed]`"
        ) from exc
    return qt


def _qobj_to_ndarray(qobj: Any) -> np.ndarray:
    """Extract a dense NumPy array safely under QuTiP 5 (supports CSR, Dia, and Dense layouts)."""
    arr = np.asarray(qobj.full())
    if np.iscomplexobj(arr) and float(np.max(np.abs(arr.imag))) == 0.0:
        return np.real(arr).astype(np.float64)
    return arr


def to_qutip(
    obj: MPS | MPO | StateResult,
    *,
    include_offset: bool = True,
    max_dim: int = 65536,
) -> Any:
    r"""Convert a small-system ``cirten`` :class:`MPS`, :class:`StateResult`, or :class:`MPO` to ``qutip.Qobj``.

    Parameters
    ----------
    obj : MPS, MPO, or StateResult
        Source ``cirten`` tensor-network object.
    include_offset : bool, optional
        Include ``MPO.energy_offset * I`` when converting an :class:`MPO` (default ``True``).
    max_dim : int, optional
        Safety cap on dense Hilbert-space dimension :math:`\prod_i d_i`.

    Returns
    -------
    qutip.Qobj
        Composite ket or operator with matching subsystem ``dims``.
    """
    qt = _import_qutip()
    if isinstance(obj, StateResult):
        obj = obj.psi
    if isinstance(obj, MPS):
        total = math.prod(obj.dims)
        if total > max_dim:
            raise ValueError(
                f"MPS Hilbert dimension {total} exceeds max_dim={max_dim}; refusing dense Qobj conversion"
            )
        vec = obj.to_statevector()
        return qt.Qobj(vec, dims=[list(obj.dims), [1]])
    if isinstance(obj, MPO):
        total = math.prod(obj.dims)
        if total > max_dim:
            raise ValueError(
                f"MPO Hilbert dimension {total} exceeds max_dim={max_dim}; refusing dense Qobj conversion"
            )
        mat = obj.to_dense_matrix(include_offset=include_offset)
        return qt.Qobj(mat, dims=[list(obj.dims), list(obj.dims)])
    raise TypeError(f"Expected MPS, MPO, or StateResult, got {type(obj).__name__}")


def from_qutip(
    qobj: Any,
    *,
    sites: Sequence[Site] | None = None,
    max_bond_dim: int | None = None,
    svd_min: float = 1e-13,
) -> MPS | MPO:
    r"""Convert a ``qutip.Qobj`` ket or operator into a ``cirten`` :class:`MPS` or :class:`MPO`.

    Parameters
    ----------
    qobj : qutip.Qobj
        QuTiP ket (returns :class:`MPS`) or square operator (returns :class:`MPO`).
    sites : Sequence[Site] or None, optional
        Optional site descriptors matching ``qobj.dims[0]``; defaults to plain ``Site(d)``.
    max_bond_dim : int or None, optional
        Optional bond-dimension cap during SVD decomposition.
    svd_min : float, optional
        Relative SVD truncation threshold (default ``1e-13``).

    Returns
    -------
    MPS or MPO
        Canonical :class:`MPS` (preserving ket norm) or SVD-factorized :class:`MPO`.
    """
    qt = _import_qutip()
    if not isinstance(qobj, qt.Qobj):
        raise TypeError(f"Expected qutip.Qobj, got {type(qobj).__name__}")
    if not (qobj.isket or qobj.isoper):
        raise ValueError(f"Unsupported Qobj type {qobj.type!r}; expected 'ket' or 'oper'")

    raw_dims = [int(d) for d in qobj.dims[0]]
    if sites is not None:
        site_tuple = tuple(sites)
        if tuple(s.dim for s in site_tuple) != tuple(raw_dims):
            raise ValueError(
                f"Provided sites dims {tuple(s.dim for s in site_tuple)} do not match "
                f"Qobj dims {tuple(raw_dims)}"
            )
    else:
        site_tuple = tuple(Site(d, name=f"q{i}") for i, d in enumerate(raw_dims))

    arr = _qobj_to_ndarray(qobj)
    if qobj.isket:
        return MPS.from_statevector(
            site_tuple, arr.reshape(-1), max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=False
        )
    if [int(d) for d in qobj.dims[1]] != raw_dims:
        raise ValueError("Only square operators (matching bra/ket dims) can convert to MPO")
    w_tensors = dense_operator_to_mpo_tensors(
        arr, tuple(raw_dims), max_bond_dim=max_bond_dim, svd_min=svd_min
    )
    return MPO(site_tuple, w_tensors)
