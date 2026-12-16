r"""``cirten`` — Circuit Tensor Networks.

Focused tensor-network eigensolvers (DMRG, MTDMRG, DMRG-X, MTDMRG-X, Finite-MPS
Tangent-Space QEA, TDVP, and matrix-free ED) for many-body Hamiltonians in
superconducting circuits, including Josephson junction arrays, qubit lattices, and
quantum error correction (QEC).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

from .analysis import (
    bare_overlaps,
    correlator,
    effective_pauli_hamiltonian,
    entanglement_entropy,
    expectation,
    match_bare_states,
    transition_elements,
)
from .dmrg import dmrg
from .ed import exact_diag
from .excitations import TangentSpace, tangent_excitations
from .mpo import MPO, MPOBuilder
from .mps import MPS
from .ordering import order_sites
from .results import SpectralResult, SpectrumResult, StateResult, TDVPResult
from .site import Site
from .tdvp import spectral_function, tdvp

try:
    __version__ = _package_version("cirten")
except PackageNotFoundError:  # pragma: no cover - uninstalled source checkout
    __version__ = "0.0.0+unknown"

__all__ = [
    "MPO",
    "MPS",
    "MPOBuilder",
    "Site",
    "SpectralResult",
    "SpectrumResult",
    "StateResult",
    "TDVPResult",
    "TangentSpace",
    "__version__",
    "bare_overlaps",
    "correlator",
    "dmrg",
    "effective_pauli_hamiltonian",
    "entanglement_entropy",
    "exact_diag",
    "expectation",
    "match_bare_states",
    "order_sites",
    "spectral_function",
    "tangent_excitations",
    "tdvp",
    "transition_elements",
]
