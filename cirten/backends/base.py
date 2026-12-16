r"""Backend protocol decoupling ``cirten`` solvers from concrete tensor-network engines."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from ..mpo import MPO
from ..mps import MPS

__all__ = ["SolverBackend"]


@runtime_checkable
class SolverBackend(Protocol):
    r"""Minimal protocol implemented by CPU (TeNPy) and future GPU DMRG/TDVP backends.

    Implementations accept canonical ``cirten`` :class:`MPO` and :class:`MPS` objects and
    must return pure ``cirten`` :class:`MPS` states (never exposing backend-native tensor
    objects to callers).
    """

    @property
    def name(self) -> str:
        """Short backend identifier (e.g., ``'tenpy'``)."""
        ...

    def ground_state(
        self,
        hamiltonian: MPO,
        *,
        init_state: MPS | None = None,
        max_bond_dim: int = 128,
        svd_min: float = 1e-12,
        max_sweeps: int = 30,
        tol_energy: float = 1e-9,
        tol_entropy: float = 1e-6,
        two_site: bool = False,
        mixer: bool = True,
        orthogonal_to: Sequence[MPS] | None = None,
    ) -> tuple[MPS, float, float, bool, dict[str, Any]]:
        """Solve the lowest eigenstate (optionally orthogonal to ``orthogonal_to``).

        Returns
        -------
        tuple[MPS, float, float, bool, dict[str, Any]]
            ``(psi, energy_shifted, max_trunc_err, converged, info)``.
        """
        ...

    def tdvp_evolve(
        self,
        hamiltonian: MPO,
        init_state: MPS,
        *,
        dt: float,
        n_steps: int,
        max_bond_dim: int = 96,
        svd_min: float = 1e-11,
        two_site_warmup_steps: int = 6,
        energy_scale: float = 1.0,
        energy_shift: float = 0.0,
        on_step: Callable[[int, MPS], None] | None = None,
    ) -> tuple[MPS, dict[str, Any]]:
        """Evolve ``init_state`` under ``exp(-i * energy_scale * (H - energy_shift) * t)``.

        Invokes ``on_step(step_idx, psi_t)`` for ``step_idx = 0 .. n_steps`` and returns
        ``(final_psi, info)``.
        """
        ...
