r"""Structured result containers for ``cirten`` eigensolvers and time-evolution routines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .mps import MPS

__all__ = [
    "SpectralResult",
    "SpectrumResult",
    "StateResult",
    "TDVPResult",
]


@dataclass
class StateResult:
    r"""Single eigenstate with energy, variance certificate, and entanglement diagnostics.

    Every solver attaches the exact MPO energy variance

    .. math::
        \sigma^2 = \langle \psi \vert H^2 \vert \psi \rangle
        - \langle \psi \vert H \vert \psi \rangle^2

    evaluated without re-truncating ``psi``, together with bond dimensions and
    half-chain/all-bond von Neumann entanglement entropies.

    Parameters
    ----------
    psi : MPS
        Converged canonical matrix product state.
    energy : float
        Total eigenenergy including ``energy_offset`` (in Hamiltonian energy units).
    energy_shifted : float
        Eigenenergy of the shifted MPO excluding ``energy_offset``.
    energy_offset : float
        Constant energy offset carried from the Hamiltonian MPO.
    variance : float
        Nonnegative MPO energy variance :math:`\sigma^2`.
    std : float
        Energy standard deviation :math:`\sigma = \sqrt{\sigma^2}`.
    truncation_error : float
        Maximum discarded SVD weight recorded in the final sweep (0.0 if exact).
    bond_dims : tuple[int, ...]
        Internal MPS bond dimensions :math:`(\chi_1, \dots, \chi_{L-1})`.
    entanglement_entropy : np.ndarray
        Von Neumann entanglement entropy across every internal bond.
    max_entropy : float
        Maximum bond entanglement entropy ``max(entanglement_entropy, default=0.0)``.
    converged : bool
        Whether the solver met its configured stopping tolerances.
    ritz_residual : float or None, optional
        Exact Krylov/Lanczos Ritz residual :math:`\beta \lvert s_{\mathrm{last}} \rvert`
        when computed via a Krylov subspace solver.
    info : dict[str, Any], optional
        Additional solver metadata (sweep count, backend name, wall time, warnings).
    """

    psi: MPS
    energy: float
    energy_shifted: float
    energy_offset: float
    variance: float
    std: float
    truncation_error: float
    bond_dims: tuple[int, ...]
    entanglement_entropy: np.ndarray
    max_entropy: float
    converged: bool
    ritz_residual: float | None = None
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def max_bond_dim(self) -> int:
        """Maximum internal bond dimension of the state."""
        return max(self.bond_dims, default=1)

    def high_energy_error_bound(self, delta_e_high: float) -> float:
        r"""Estimate the second-order energy error :math:`\sigma^2 / \Delta E_{\mathrm{high}}`.

        Useful when high-frequency auxiliary modes (e.g., 50--200 GHz rung or array
        modes) inflate raw :math:`\sigma` while shifting low-energy eigenvalues only at
        second order.

        Parameters
        ----------
        delta_e_high : float
            Characteristic energy gap to the high-frequency sector (positive).

        Returns
        -------
        float
            Estimated energy error scale :math:`\sigma^2 / \Delta E_{\mathrm{high}}`.
        """
        if delta_e_high <= 0.0:
            raise ValueError(f"delta_e_high must be positive, got {delta_e_high}")
        return float(self.variance / delta_e_high)


@dataclass
class SpectrumResult:
    r"""Collection of eigenstates, sorted energies, and per-state accuracy certificates.

    Parameters
    ----------
    states : list[StateResult]
        Individual eigenstate results ordered consistently with ``energies``.
    energies : np.ndarray
        Total energies including ``energy_offset`` for each state.
    energies_shifted : np.ndarray
        Shifted MPO energies excluding ``energy_offset``.
    excitation_energies : np.ndarray
        Excitation energies relative to the reference/ground energy.
    variances : np.ndarray
        Exact MPO variances :math:`\sigma_m^2` for each state.
    ritz_residuals : np.ndarray or None, optional
        Exact Ritz residuals for Krylov/Block-Lanczos eigenstates, if available.
    method : str, optional
        Solver identifier (e.g., ``"dmrg"``, ``"dmrg_x"``, ``"mtdmrg_x"``, ``"qea"``, ``"ed"``).
    info : dict[str, Any], optional
        Aggregate solver diagnostics and convergence flags.
    """

    states: list[StateResult]
    energies: np.ndarray
    energies_shifted: np.ndarray
    excitation_energies: np.ndarray
    variances: np.ndarray
    ritz_residuals: np.ndarray | None = None
    method: str = ""
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n_states(self) -> int:
        """Number of eigenstates stored in this spectrum."""
        return len(self.states)


@dataclass
class TDVPResult:
    r"""Real-time TDVP trajectory observables and numerical-health diagnostics.

    Parameters
    ----------
    times : np.ndarray
        Evaluation times (in inverse angular-frequency units or ns when
        ``energy_scale = 2 * pi``).
    states : list[MPS]
        Saved MPS snapshots (final state only unless ``store_states=True``).
    expectations : dict[str, np.ndarray]
        Time series of requested local/MPO expectation values or overlaps.
    max_bond_dim : int
        Maximum MPS bond dimension reached during evolution.
    max_entropy : float
        Maximum bond entanglement entropy reached during evolution.
    norm_drift : float
        Maximum deviation :math:`\max_t \lvert \lVert \psi(t)\rVert - \lVert \psi(0)\rVert\rvert`.
    truncation_error : float, optional
        Cumulative discarded SVD weight accumulated during 2-site warmup steps.
    info : dict[str, Any], optional
        Additional backend diagnostics (such as ``warmup_max_bond_dim``).
    """

    times: np.ndarray
    states: list[MPS]
    expectations: dict[str, np.ndarray]
    max_bond_dim: int
    max_entropy: float
    norm_drift: float
    truncation_error: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class SpectralResult:
    r"""Time-domain autocorrelators and frequency-resolved dynamical spectral functions.

    Computes

    .. math::
        C_{AB}(t) = \langle G \vert (A - \langle A \rangle_G)^\dagger\,
        e^{-i\,\mathrm{scale}\,(H - E_0) t}\,(B - \langle B \rangle_G)\vert G\rangle

    and its windowed Fourier transform :math:`S_{AB}(f)`.

    Parameters
    ----------
    times : np.ndarray
        Time grid (e.g., in ns when ``energy_scale = 2 * pi`` for GHz Hamiltonians).
    freqs : np.ndarray
        Frequency grid (e.g., in GHz when ``energy_scale = 2 * pi``).
    correlators : dict[str, np.ndarray]
        Complex time-domain correlation functions keyed by probe name.
    spectra : dict[str, np.ndarray]
        Frequency-resolved spectral densities keyed by probe name.
    seed_norm_sq : float
        Connected variance :math:`\langle G\vert (B - \langle B\rangle_G)^\dagger (B - \langle B\rangle_G) \vert G\rangle`.
    window_fwhm : float
        Full-width at half-maximum of the applied spectral window in frequency units.
    max_bond_dim : int
        Maximum MPS bond dimension reached during TDVP evolution.
    max_entropy : float
        Maximum bond entanglement entropy reached during TDVP evolution.
    norm_drift : float
        Maximum norm drift observed during TDVP evolution.
    truncation_error : float, optional
        Cumulative discarded SVD weight accumulated during 2-site warmup steps.
    """

    times: np.ndarray
    freqs: np.ndarray
    correlators: dict[str, np.ndarray]
    spectra: dict[str, np.ndarray]
    seed_norm_sq: float
    window_fwhm: float
    max_bond_dim: int
    max_entropy: float
    norm_drift: float
    truncation_error: float = 0.0
