r"""Real-time projector-splitting TDVP and dynamical spectral functions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from ._ops import renyi_entropy
from .backends import SolverBackend, get_backend
from .excitations import TangentSpace
from .mpo import MPO
from .mps import MPS
from .results import SpectralResult, StateResult, TDVPResult

__all__ = ["spectral_function", "tdvp"]


def _uniform_dt(times: np.ndarray) -> tuple[float, int]:
    """Validate a uniformly spaced time grid starting at ``t[0] == 0``."""
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("times must be a 1D array with at least 2 points")
    if abs(t[0]) > 1e-14:
        raise ValueError(f"times must start at 0.0, got {t[0]}")
    diffs = np.diff(t)
    dt = float(diffs[0])
    if dt <= 0.0 or not np.allclose(diffs, dt, rtol=1e-9, atol=1e-12):
        raise ValueError("times must be strictly increasing with uniform step size dt")
    return dt, len(t) - 1


def tdvp(
    hamiltonian: MPO,
    init_state: MPS,
    times: np.ndarray,
    *,
    max_bond_dim: int = 96,
    svd_min: float = 1e-11,
    two_site_warmup_steps: int = 6,
    energy_scale: float = 1.0,
    energy_shift: float = 0.0,
    observables: Mapping[str, MPO] | None = None,
    store_states: bool = False,
    backend: str | SolverBackend = "tenpy",
    check_hermitian: bool = True,
) -> TDVPResult:
    r"""Evolve an MPS in real time under :math:`e^{-i\,\mathrm{energy\_scale}\,(H_{\mathrm{shifted}} - E_{\mathrm{shift}}) t}`.

    Uses ``two_site_warmup_steps`` of 2-site TDVP to expand bond dimensions up to
    ``max_bond_dim``, followed by norm-preserving 1-site TDVP via ``backend``. Note that
    ``energy_shift`` is subtracted from the shifted MPO ``H`` (excluding
    ``hamiltonian.energy_offset``; pass ``res.energy_shifted`` from :func:`dmrg`).

    Parameters
    ----------
    hamiltonian : MPO
        Hermitian finite Hamiltonian MPO.
    init_state : MPS
        Initial state at :math:`t = 0` (its norm is preserved throughout evolution).
    times : np.ndarray
        Uniformly spaced time grid starting at ``0.0`` (e.g., ns when
        ``energy_scale = 2 * pi`` for GHz Hamiltonians).
    max_bond_dim : int, optional
        Maximum MPS bond dimension during evolution.
    svd_min : float, optional
        SVD truncation cutoff during 2-site warmup steps.
    two_site_warmup_steps : int, optional
        Number of initial 2-site TDVP steps before switching to 1-site TDVP.
    energy_scale : float, optional
        Angular-frequency conversion factor (``1.0`` for natural :math:`\hbar = 1` units;
        ``2 * np.pi`` for Hamiltonians in GHz and times in ns).
    energy_shift : float, optional
        Scalar energy subtracted from the shifted Hamiltonian MPO to remove global phase
        oscillations (use ``StateResult.energy_shifted``).
    observables : Mapping[str, MPO] or None, optional
        Optional named MPO observables measured at every time step (including each
        observable's ``energy_offset``).
    store_states : bool, optional
        If ``True``, retain every intermediate MPS; otherwise keep only the final state.
    backend : str or SolverBackend, optional
        Backend name (``'tenpy'``) or custom :class:`SolverBackend` instance.
    check_hermitian : bool, optional
        Verify ``hamiltonian.is_hermitian()`` before evolving.

    Returns
    -------
    TDVPResult
        Time grid, stored state(s), measured observables, and numerical-health diagnostics.
    """
    if check_hermitian and not hamiltonian.is_hermitian():
        raise ValueError("tdvp requires a Hermitian MPO")
    if init_state.L != hamiltonian.L or init_state.dims != hamiltonian.dims:
        raise ValueError(
            f"init_state shape (L={init_state.L}, dims={init_state.dims}) does not match "
            f"hamiltonian (L={hamiltonian.L}, dims={hamiltonian.dims})"
        )
    if init_state.norm <= 0.0:
        raise ValueError("init_state must have strictly positive norm")
    if energy_scale <= 0.0:
        raise ValueError(f"energy_scale must be positive, got {energy_scale}")
    dt, n_steps = _uniform_dt(times)
    t_arr = np.asarray(times, dtype=np.float64).copy()
    eng = get_backend(backend)

    obs_dict = dict(observables or {})
    for name, op_mpo in obs_dict.items():
        if op_mpo.L != hamiltonian.L or op_mpo.dims != hamiltonian.dims:
            raise ValueError(f"Observable {name!r} does not match hamiltonian dimensions")

    exp_out = {name: np.zeros(len(t_arr), dtype=np.complex128) for name in obs_dict}
    saved_states: list[MPS] = []
    max_ent = 0.0

    def on_step(step_idx: int, psi_t: MPS) -> None:
        nonlocal max_ent
        for name, op_mpo in obs_dict.items():
            exp_out[name][step_idx] = complex(op_mpo.expectation(psi_t, include_offset=True))
        s_all = psi_t.all_singular_values()
        if s_all:
            max_ent = max(max_ent, max(renyi_entropy(sv, alpha=1.0) for sv in s_all))
        if store_states or step_idx == n_steps:
            saved_states.append(psi_t.copy())

    _, info = eng.tdvp_evolve(
        hamiltonian,
        init_state,
        dt=dt,
        n_steps=n_steps,
        max_bond_dim=max_bond_dim,
        svd_min=svd_min,
        two_site_warmup_steps=two_site_warmup_steps,
        energy_scale=energy_scale,
        energy_shift=energy_shift,
        on_step=on_step,
    )
    return TDVPResult(
        times=t_arr,
        states=saved_states,
        expectations=exp_out,
        max_bond_dim=int(info.get("max_bond_dim", init_state.max_bond_dim)),
        max_entropy=float(max_ent),
        norm_drift=float(info.get("norm_drift", 0.0)),
        truncation_error=float(info.get("truncation_error", 0.0)),
        info=dict(info),
    )


def _chunked_fourier_transform(
    freqs: np.ndarray,
    times: np.ndarray,
    weighted_corr: np.ndarray,
    energy_scale: float,
    *,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute ``int_0^T exp(i * energy_scale * f * t) * weighted_corr(t) dt`` in bounded memory."""
    out = np.empty(len(freqs), dtype=np.complex128)
    for start in range(0, len(freqs), chunk_size):
        stop = min(start + chunk_size, len(freqs))
        phase = np.exp(1j * energy_scale * np.outer(freqs[start:stop], times))
        out[start:stop] = phase @ weighted_corr
    return out


def _validate_spectral_inputs(
    hamiltonian: MPO,
    dt: float,
    t_max: float,
    energy_scale: float,
    freq_max: float,
    n_freq: int,
    tangent_space: TangentSpace | None,
) -> None:
    """Validate frequency/time parameters and optional prebuilt tangent space."""
    if dt <= 0.0 or t_max <= 0.0:
        raise ValueError(f"dt and t_max must be positive, got dt={dt}, t_max={t_max}")
    if energy_scale <= 0.0:
        raise ValueError(f"energy_scale must be positive, got {energy_scale}")
    if freq_max <= 0.0 or int(n_freq) < 2:
        raise ValueError(f"freq_max must be > 0 and n_freq >= 2, got {freq_max}, {n_freq}")
    nyquist = float(np.pi / (energy_scale * dt))
    if freq_max > nyquist * (1.0 + 1e-12):
        raise ValueError(
            f"freq_max={freq_max} exceeds Nyquist frequency {nyquist:.6g} for dt={dt} and "
            f"energy_scale={energy_scale}"
        )
    if tangent_space is not None and tangent_space.hamiltonian is not hamiltonian:
        raise ValueError("Supplied tangent_space was constructed for a different Hamiltonian MPO")


def spectral_function(
    hamiltonian: MPO,
    ground_state: MPS | StateResult,
    seed_coeffs: Sequence[float | complex] | np.ndarray,
    seed_ops: Sequence[str | np.ndarray],
    probes: Mapping[str, tuple[Sequence[float | complex] | np.ndarray, Sequence[str | np.ndarray]]],
    *,
    dt: float = 0.05,
    t_max: float = 20.0,
    max_bond_dim: int = 96,
    svd_min: float = 1e-11,
    two_site_warmup_steps: int = 6,
    energy_scale: float = 2.0 * np.pi,
    freq_max: float = 2.0,
    n_freq: int = 1001,
    window: Literal["gaussian", "hann"] = "gaussian",
    sigma_t: float | None = None,
    hermitian_cross: bool = True,
    tangent_space: TangentSpace | None = None,
    backend: str | SolverBackend = "tenpy",
) -> SpectralResult:
    r"""Compute dynamical spectral densities :math:`S_{AB}(f)` via real-time TDVP.

    Evolves the normalized tangent-space seed state
    :math:`\lvert \psi_{\mathrm{seed}}(0)\rangle = (B - \langle B\rangle_G)\lvert G\rangle / \sigma_B`
    under :math:`e^{-i\,\mathrm{energy\_scale}\,(H - E_0) t}`, evaluates overlaps

    .. math::
        C_{AB}(t) = \langle G\vert (A - \langle A\rangle_G)^\dagger\,
        e^{-i\,\mathrm{energy\_scale}\,(H - E_0) t}\,(B - \langle B\rangle_G)\vert G\rangle,

    and transforms via the normalized two-sided integral

    .. math::
        S_{AB}(f) = \frac{\mathrm{energy\_scale}}{\pi}\,\operatorname{Re}
        \int_0^{t_{\max}} e^{i\,\mathrm{energy\_scale}\,f t}\, W(t)\, C_{AB}(t)\,dt

    so that the auto-correlator sum rule :math:`\int S_{BB}(f)\,df = \sigma_B^2` holds for
    every positive ``energy_scale`` (with ``energy_scale = 2 * pi`` corresponding to GHz
    frequencies and ns times, and ``energy_scale = 1`` corresponding to angular frequencies).
    For general complex cross-correlators where :math:`C_{AB}(-t) \neq C_{AB}(t)^*`, set
    ``hermitian_cross=False`` to retain the full complex one-sided transform.
    """
    _validate_spectral_inputs(hamiltonian, dt, t_max, energy_scale, freq_max, n_freq, tangent_space)
    ts = tangent_space if tangent_space is not None else TangentSpace(hamiltonian, ground_state)

    v_seed, seed_norm_sq = ts.project_linear_operator(seed_coeffs, seed_ops)
    if seed_norm_sq <= 1e-24:
        raise ValueError("Seed operator has zero connected variance in the ground state")
    seed_norm = float(np.sqrt(seed_norm_sq))
    psi_seed = ts.to_mps(
        v_seed / seed_norm, compress_svd_min=svd_min, compress_max_bond_dim=max_bond_dim
    )
    psi_seed_c = psi_seed.astype(np.complex128)

    probe_mps: dict[str, tuple[MPS, float]] = {}
    for name, (p_coeffs, p_ops) in probes.items():
        vp, vp_sq = ts.project_linear_operator(p_coeffs, p_ops)
        if vp_sq <= 1e-24:
            probe_mps[name] = (psi_seed_c, 0.0)
        else:
            p_norm = float(np.sqrt(vp_sq))
            pmps = ts.to_mps(
                vp / p_norm, compress_svd_min=svd_min, compress_max_bond_dim=max_bond_dim
            )
            probe_mps[name] = (pmps.astype(np.complex128), p_norm)

    n_steps = max(1, round(t_max / dt))
    times = np.arange(n_steps + 1, dtype=np.float64) * float(dt)
    correlators = {name: np.zeros(n_steps + 1, dtype=np.complex128) for name in probes}
    max_ent = 0.0

    def on_step(step_idx: int, psi_t: MPS) -> None:
        nonlocal max_ent
        s_all = psi_t.all_singular_values()
        if s_all:
            max_ent = max(max_ent, max(renyi_entropy(sv, alpha=1.0) for sv in s_all))
        for name, (pmps, p_norm) in probe_mps.items():
            if p_norm > 0.0:
                correlators[name][step_idx] = (p_norm * seed_norm) * complex(pmps.overlap(psi_t))

    eng = get_backend(backend)
    _, info = eng.tdvp_evolve(
        hamiltonian,
        psi_seed_c,
        dt=float(dt),
        n_steps=n_steps,
        max_bond_dim=max_bond_dim,
        svd_min=svd_min,
        two_site_warmup_steps=two_site_warmup_steps,
        energy_scale=energy_scale,
        energy_shift=ts.ground_energy_shifted,
        on_step=on_step,
    )

    freqs = np.linspace(0.0, float(freq_max), int(n_freq))
    win, fwhm = _spectral_window(times, window=window, sigma_t=sigma_t, energy_scale=energy_scale)
    trapz_w = np.ones_like(times) * float(dt)
    trapz_w[0] *= 0.5
    trapz_w[-1] *= 0.5
    norm_factor = float(energy_scale) / np.pi

    spectra: dict[str, np.ndarray] = {}
    for name, corr in correlators.items():
        ft = _chunked_fourier_transform(freqs, times, win * trapz_w * corr, float(energy_scale))
        if hermitian_cross or name == "auto":
            spectra[name] = norm_factor * np.real(ft)
        else:
            spectra[name] = norm_factor * ft

    return SpectralResult(
        times=times,
        freqs=freqs,
        correlators=correlators,
        spectra=spectra,
        seed_norm_sq=float(seed_norm_sq),
        window_fwhm=float(fwhm),
        max_bond_dim=int(info.get("max_bond_dim", max_bond_dim)),
        max_entropy=float(max_ent),
        norm_drift=float(info.get("norm_drift", 0.0)),
        truncation_error=float(info.get("truncation_error", 0.0)),
    )


def _spectral_window(
    times: np.ndarray,
    *,
    window: Literal["gaussian", "hann"],
    sigma_t: float | None,
    energy_scale: float,
) -> tuple[np.ndarray, float]:
    """Return time-domain apodization window and exact linear-FT frequency FWHM."""
    t_max = float(times[-1])
    if window == "gaussian":
        sig = t_max / 4.0 if sigma_t is None else float(sigma_t)
        if sig <= 0.0:
            raise ValueError(f"sigma_t must be positive, got {sig}")
        win = np.exp(-0.5 * (times / sig) ** 2)
        fwhm = float(2.0 * np.sqrt(2.0 * np.log(2.0)) / (energy_scale * sig))
        return win, fwhm
    if window == "hann":
        win = 0.5 * (1.0 + np.cos(np.pi * times / t_max))
        # Exact linear Fourier transform of 0.5*(1 + cos(pi*t/T)) on [-T, T] has FWHM = 2*pi/(s*T).
        fwhm = float(2.0 * np.pi / (energy_scale * t_max))
        return win, fwhm
    raise ValueError(f"Unknown window {window!r}; expected 'gaussian' or 'hann'")
