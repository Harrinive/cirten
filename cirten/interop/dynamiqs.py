r"""Lazy ``dynamiqs`` projection of many-body MPS eigenstate manifolds for pulse-level control."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..analysis import transition_elements
from ..mpo import MPO
from ..mps import MPS
from ..results import SpectrumResult, StateResult

__all__ = ["to_dynamiqs"]


def _validate_orthonormal_gram(mps_list: list[MPS], tol: float) -> None:
    """Verify mutual orthonormality of projected manifold states."""
    m = len(mps_list)
    gram = np.zeros((m, m), dtype=np.complex128)
    for j in range(m):
        for k in range(j, m):
            ov = complex(mps_list[j].overlap(mps_list[k]))
            gram[j, k] = ov
            gram[k, j] = np.conj(ov)
    gram_err = float(np.max(np.abs(gram - np.eye(m, dtype=np.complex128))))
    if gram_err > float(tol):
        raise ValueError(
            f"Input manifold states must be orthonormal (max |Gram - I| = {gram_err:.3e} > {tol})"
        )


def _project_drive_matrix(
    mps_list: list[MPS],
    op_spec: MPO | tuple[Sequence[float | complex] | np.ndarray, Sequence[str | np.ndarray]],
    *,
    include_offset: bool,
) -> np.ndarray:
    """Project one MPO or linear drive operator onto ``mps_list``."""
    m = len(mps_list)
    mat = np.zeros((m, m), dtype=np.complex128)
    if isinstance(op_spec, MPO):
        for j in range(m):
            for k in range(m):
                mat[j, k] = complex(
                    op_spec.expectation(mps_list[k], bra=mps_list[j], include_offset=include_offset)
                )
        return mat
    coeffs, local_ops = op_spec
    for j in range(m):
        for k in range(m):
            mat[j, k] = complex(
                transition_elements(mps_list[j], mps_list[k], local_ops, coeffs=coeffs)
            )
    return mat


def to_dynamiqs(
    states: SpectrumResult | Sequence[MPS | StateResult],
    hamiltonian: MPO,
    *,
    drive_ops: Mapping[
        str, MPO | tuple[Sequence[float | complex] | np.ndarray, Sequence[str | np.ndarray]]
    ]
    | None = None,
    unit_scale: float = 2.0 * np.pi,
    include_offset: bool = True,
    as_array: bool = False,
    check_hermitian: bool = True,
    orthonormality_tol: float = 1e-6,
) -> dict[str, Any]:
    r"""Project a low-energy orthonormal manifold of MPS eigenstates into effective ``dynamiqs`` operators.

    Computes the effective :math:`M \times M` Hamiltonian

    .. math::
        H_{\mathrm{eff}}[m, n] = \mathrm{unit\_scale}\, \langle \Phi_m \vert H \vert \Phi_n \rangle

    and optional drive matrices :math:`O_{\mathrm{eff}}[m, n] = \langle \Phi_m \vert O \vert \Phi_n \rangle`.
    With the default ``unit_scale = 2 * pi``, Hamiltonians in GHz convert directly to
    angular frequency units (``rad/ns``) expected by ``dynamiqs`` / ``qontrol`` time evolution.

    Parameters
    ----------
    states : SpectrumResult or Sequence[MPS or StateResult]
        Low-energy orthonormal MPS manifold :math:`\{\lvert \Phi_m \rangle\}_{m=0}^{M-1}`.
    hamiltonian : MPO
        Many-body Hermitian Hamiltonian MPO to project.
    drive_ops : Mapping[str, MPO or tuple[coeffs, local_ops]] or None, optional
        Named drive operators specified either as an :class:`MPO` or as a linear operator
        ``(coeffs, local_ops)`` evaluated via :func:`cirten.transition_elements`.
    unit_scale : float, optional
        Angular-frequency conversion factor multiplying ``H_eff`` (default ``2 * pi`` for
        GHz to ``rad/ns``).
    include_offset : bool, optional
        Include ``energy_offset`` consistently in both ``H0`` and MPO ``drive_ops`` (default ``True``).
    as_array : bool, optional
        If ``True``, return raw ``np.ndarray`` matrices without importing ``dynamiqs``; if
        ``False`` (default), fail fast if ``dynamiqs`` is absent and wrap outputs with
        ``dynamiqs.asqarray``.
    check_hermitian : bool, optional
        Verify ``hamiltonian.is_hermitian()`` before projection (default ``True``).
    orthonormality_tol : float, optional
        Maximum allowed deviation :math:`\max_{j,k} \lvert \langle\Phi_j\vert\Phi_k\rangle - \delta_{jk}\rvert`.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``'H0'``, ``'drive_ops'``, ``'dims'`` (``(M,)``), and ``'unit_scale'``.
    """
    dq_mod: Any = None
    if not as_array:
        try:
            dq_mod = importlib.import_module("dynamiqs")
        except ImportError as exc:
            raise ImportError(
                "dynamiqs is required when as_array=False in cirten.interop.to_dynamiqs; "
                'install with `pip install "cirten[control]"` or pass as_array=True for NumPy arrays'
            ) from exc

    if check_hermitian and not hamiltonian.is_hermitian():
        raise ValueError(
            "to_dynamiqs requires a Hermitian Hamiltonian MPO (pass check_hermitian=False to override)"
        )

    raw_list = list(states.states) if isinstance(states, SpectrumResult) else list(states)
    mps_list = [s.psi if isinstance(s, StateResult) else s for s in raw_list]
    m = len(mps_list)
    if m == 0:
        raise ValueError("to_dynamiqs requires at least one MPS state")
    _validate_orthonormal_gram(mps_list, orthonormality_tol)

    h_eff = np.zeros((m, m), dtype=np.complex128)
    for j in range(m):
        for k in range(m):
            h_eff[j, k] = unit_scale * complex(
                hamiltonian.expectation(mps_list[k], bra=mps_list[j], include_offset=include_offset)
            )
    if check_hermitian:
        h_eff = 0.5 * (h_eff + h_eff.conj().T)

    proj_drives = {
        name: _project_drive_matrix(mps_list, op_spec, include_offset=include_offset)
        for name, op_spec in (drive_ops or {}).items()
    }

    if as_array:
        return {
            "H0": h_eff,
            "drive_ops": proj_drives,
            "dims": (m,),
            "unit_scale": float(unit_scale),
        }

    return {
        "H0": dq_mod.asqarray(h_eff, dims=(m,)),
        "drive_ops": {k: dq_mod.asqarray(v, dims=(m,)) for k, v in proj_drives.items()},
        "dims": (m,),
        "unit_scale": float(unit_scale),
    }
