r"""Unified variational MPS eigensolver covering DMRG, MTDMRG, DMRG-X, and MTDMRG-X."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._dmrg_x import run_mtmps_dmrg
from ._ops import renyi_entropy
from .backends import SolverBackend, get_backend
from .mpo import MPO
from .mps import MPS
from .results import SpectrumResult, StateResult

__all__ = ["dmrg"]


def _validate_state_matches_mpo(psi: MPS, hamiltonian: MPO, label: str) -> None:
    """Validate that an ``MPS`` matches the length and local dimensions of ``hamiltonian``."""
    if psi.L != hamiltonian.L or psi.dims != hamiltonian.dims:
        raise ValueError(
            f"{label} shape (L={psi.L}, dims={psi.dims}) does not match "
            f"hamiltonian (L={hamiltonian.L}, dims={hamiltonian.dims})"
        )


def _build_state_result(
    hamiltonian: MPO,
    psi: MPS,
    *,
    energy_shifted: float | None = None,
    trunc_err: float = 0.0,
    converged: bool = True,
    info: dict[str, Any] | None = None,
) -> StateResult:
    """Certify a converged MPS eigenstate with exact un-retruncated variance and entropies."""
    e_shifted = (
        float(np.real(hamiltonian.expectation(psi, include_offset=False)))
        if energy_shifted is None
        else float(energy_shifted)
    )
    offset = hamiltonian.energy_offset
    var = hamiltonian.variance(psi)
    s_all = psi.all_singular_values()
    ent = np.array([renyi_entropy(sv, alpha=1.0) for sv in s_all], dtype=np.float64)
    return StateResult(
        psi=psi,
        energy=e_shifted + offset,
        energy_shifted=e_shifted,
        energy_offset=offset,
        variance=var,
        std=float(np.sqrt(var)),
        truncation_error=float(trunc_err),
        bond_dims=psi.bond_dims,
        entanglement_entropy=ent,
        max_entropy=float(np.max(ent)) if len(ent) > 0 else 0.0,
        converged=bool(converged),
        info=dict(info or {}),
    )


def _is_single_product_config(targets: Sequence[Any], n_sites: int) -> bool:
    """Return ``True`` if ``targets`` is one product configuration ``[s_0, ..., s_{L-1}]``."""
    if len(targets) != n_sites:
        return False
    return all(isinstance(x, (int, np.integer, np.ndarray)) for x in targets)


def _normalize_target_list(
    hamiltonian: MPO,
    targets: MPS | Sequence[int | np.ndarray] | Sequence[MPS | Sequence[int | np.ndarray]],
) -> tuple[list[MPS], bool]:
    """Convert product configuration(s) or MPS object(s) into canonical target MPSs."""
    if isinstance(targets, MPS):
        _validate_state_matches_mpo(targets, hamiltonian, "target")
        return [targets.copy()], True
    seq = list(targets)
    if not seq:
        raise ValueError("targets must contain at least one target state")
    if _is_single_product_config(seq, hamiltonian.L):
        cfg: list[int | np.ndarray] = [
            x if isinstance(x, np.ndarray) else int(x)  # type: ignore[arg-type]
            for x in seq
        ]
        return [MPS.from_product(hamiltonian.sites, cfg, normalize=True)], True

    out: list[MPS] = []
    for idx, item in enumerate(seq):
        if isinstance(item, MPS):
            _validate_state_matches_mpo(item, hamiltonian, f"targets[{idx}]")
            out.append(item.copy())
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            out.append(MPS.from_product(hamiltonian.sites, item, normalize=True))
        else:
            raise TypeError(
                f"targets[{idx}] must be an MPS or a length-{hamiltonian.L} product configuration, "
                f"got {type(item).__name__}"
            )
    return out, False


def _make_excited_seed(hamiltonian: MPO, state_idx: int) -> MPS:
    """Create a symmetry-breaking single-site product seed for orthogonalized DMRG."""
    cfg = [0] * hamiltonian.L
    excite_sites = [i for i, d in enumerate(hamiltonian.dims) if d > 1]
    if excite_sites:
        s_idx = excite_sites[(state_idx - 1) % len(excite_sites)]
        lvl = 1 + ((state_idx - 1) // len(excite_sites)) % (hamiltonian.dims[s_idx] - 1)
        cfg[s_idx] = lvl
    return MPS.from_product(hamiltonian.sites, cfg, normalize=True)


def _package_spectrum(
    states: list[StateResult], *, method: str, info: dict[str, Any] | None = None
) -> SpectrumResult:
    """Sort states by shifted energy and assemble a :class:`SpectrumResult`."""
    ordered = sorted(states, key=lambda r: r.energy_shifted)
    energies = np.array([r.energy for r in ordered], dtype=np.float64)
    e_shifted = np.array([r.energy_shifted for r in ordered], dtype=np.float64)
    variances = np.array([r.variance for r in ordered], dtype=np.float64)
    return SpectrumResult(
        states=ordered,
        energies=energies,
        energies_shifted=e_shifted,
        excitation_energies=e_shifted - e_shifted[0],
        variances=variances,
        method=method,
        info=dict(info or {}),
    )


def _validate_mtmps_unused_kwargs(
    *,
    mode_label: str,
    init_state: MPS | None,
    two_site: bool | None,
    mixer: bool | None,
    tol_entropy: float | None,
    backend: str | SolverBackend,
    n_states: int | None = None,
    multitarget: bool = False,
    orthogonal_to: Sequence[MPS | StateResult] | None = None,
) -> None:
    """Reject explicitly passed solver kwargs that are unsupported in MTMPS modes."""
    bad: list[str] = []
    if mode_label == "target" and n_states is not None:
        bad.append("n_states")
    if mode_label == "target" and multitarget:
        bad.append("multitarget")
    if init_state is not None:
        bad.append("init_state")
    if two_site is not None:
        bad.append("two_site")
    if mixer is not None:
        bad.append("mixer")
    if tol_entropy is not None:
        bad.append("tol_entropy")
    if orthogonal_to is not None:
        bad.append("orthogonal_to")
    if backend != "tenpy":
        bad.append("backend")
    if bad:
        joined = ", ".join(bad)
        raise ValueError(f"Unsupported argument(s) for {mode_label} MTMPS mode: {joined}")


def _prepare_orthogonal_mps(
    hamiltonian: MPO,
    orthogonal_to: Sequence[MPS | StateResult] | None,
    n_req: int,
    hilbert_dim: int,
) -> list[MPS]:
    """Validate and copy pre-computed orthogonal states for sequential DMRG."""
    if orthogonal_to is None:
        return []
    orth_mps: list[MPS] = []
    for idx, item in enumerate(orthogonal_to):
        psi_o = item.psi if isinstance(item, StateResult) else item
        _validate_state_matches_mpo(psi_o, hamiltonian, f"orthogonal_to[{idx}]")
        orth_mps.append(psi_o.copy())
    if len(orth_mps) + n_req > hilbert_dim:
        raise ValueError(
            f"len(orthogonal_to) + n_states = {len(orth_mps) + n_req} exceeds "
            f"total Hilbert dimension {hilbert_dim}"
        )
    return orth_mps


def dmrg(
    hamiltonian: MPO,
    *,
    n_states: int | None = None,
    targets: MPS
    | Sequence[int | np.ndarray]
    | Sequence[MPS | Sequence[int | np.ndarray]]
    | None = None,
    max_bond_dim: int = 128,
    svd_min: float = 1e-12,
    max_sweeps: int = 30,
    tol_energy: float = 1e-9,
    tol_entropy: float | None = None,
    two_site: bool | None = None,
    mixer: bool | None = None,
    multitarget: bool = False,
    init_state: MPS | None = None,
    orthogonal_to: Sequence[MPS | StateResult] | None = None,
    backend: str | SolverBackend = "tenpy",
    check_hermitian: bool = True,
    dense_threshold: int = 512,
) -> StateResult | SpectrumResult:
    r"""Solve ground, lowest-:math:`K`, or targeted interior eigenstates via variational MPS DMRG.

    Unifies all four variational DMRG quadrants (Gonzalez-Garcia et al., arXiv:2506.24109):

    - ``n_states=1`` (default), ``targets=None``: ground-state DMRG (strictly 1-site 3S with
      subspace expansion by default for :math:`O(D^3 d)` scaling at large local dimension
      :math:`d`, or 2-site when ``two_site=True``) via ``backend``.
    - ``n_states > 1, targets=None``: lowest-:math:`K` eigenstates via sequential
      orthogonalized DMRG (``multitarget=False``) or simultaneous multi-target MPS
      (``multitarget=True``, Di Paolo et al., npj QI 2021).
    - ``targets=<one state or config>``: single-target **DMRG-X** tracking the eigenstate of
      maximum overlap with ``targets``.
    - ``targets=[state_1, ...]``: **Multi-Target DMRG-X (MTDMRG-X)** resolving resonant or
      degenerate excited manifolds simultaneously with one-to-one Hungarian matching.

    Parameters
    ----------
    hamiltonian : MPO
        Hermitian finite Hamiltonian MPO.
    n_states : int or None, optional
        Number of lowest eigenstates when ``targets is None`` (default ``1``). Must not exceed
        the total Hilbert-space dimension :math:`\prod_i d_i`.
    targets : MPS, product configuration, or sequence of them, optional
        Reference state(s) for DMRG-X / MTDMRG-X. A single :class:`MPS` or single length-``L``
        product configuration returns :class:`StateResult`; a sequence returns
        :class:`SpectrumResult`.
    max_bond_dim : int, optional
        Maximum MPS bond dimension.
    svd_min : float, optional
        Relative SVD truncation threshold.
    max_sweeps : int, optional
        Maximum DMRG sweep count.
    tol_energy : float, optional
        Energy convergence tolerance.
    tol_entropy : float or None, optional
        Entanglement-entropy convergence tolerance (default ``1e-6`` for ``SolverBackend``).
    two_site : bool or None, optional
        Use two-site DMRG sweeps for ground state instead of 1-site 3S (default ``False``).
    mixer : bool or None, optional
        Enable subspace-expansion / density-matrix mixer (default ``True``).
    multitarget : bool, optional
        When ``n_states > 1`` and ``targets is None``, solve all ``n_states`` simultaneously
        in one Multi-Target MPS rather than sequential orthogonalized sweeps.
    init_state : MPS or None, optional
        Optional warm-start MPS for ground-state DMRG (e.g., continuation along a flux sweep).
    orthogonal_to : Sequence[MPS or StateResult] or None, optional
        Optional pre-computed eigenstates to project out during sequential orthogonalized DMRG
        (supported when ``targets is None`` and ``multitarget=False``).
    backend : str or SolverBackend, optional
        Backend name (``'tenpy'``) or custom :class:`SolverBackend` instance.
    check_hermitian : bool, optional
        Verify ``hamiltonian.is_hermitian()`` before solving (default ``True``).
    dense_threshold : int, optional
        Local 2-site dimension cutoff below which DMRG-X / MTDMRG-X uses exact dense
        ``eigh`` instead of matrix-free Block Shift-Invert Davidson-X / Block Lanczos.

    Returns
    -------
    StateResult or SpectrumResult
        :class:`StateResult` when solving a single ground state or single target;
        :class:`SpectrumResult` when solving multiple states or a target sequence.
    """
    if check_hermitian and not hamiltonian.is_hermitian():
        raise ValueError("dmrg requires a Hermitian MPO")
    if max_bond_dim < 1:
        raise ValueError(f"max_bond_dim must be >= 1, got {max_bond_dim}")
    hilbert_dim = math.prod(hamiltonian.dims)

    if targets is not None:
        _validate_mtmps_unused_kwargs(
            mode_label="target",
            init_state=init_state,
            two_site=two_site,
            mixer=mixer,
            tol_entropy=tol_entropy,
            backend=backend,
            n_states=n_states,
            multitarget=multitarget,
            orthogonal_to=orthogonal_to,
        )
        target_list, single_input = _normalize_target_list(hamiltonian, targets)
        if len(target_list) > hilbert_dim:
            raise ValueError(
                f"Number of targets ({len(target_list)}) exceeds Hilbert dimension {hilbert_dim}"
            )
        states_mps, evals, trunc_err, conv, info = run_mtmps_dmrg(
            hamiltonian,
            mode="target",
            n_states=len(target_list),
            targets=target_list,
            max_bond_dim=max_bond_dim,
            svd_min=svd_min,
            max_sweeps=max_sweeps,
            tol_energy=tol_energy,
            dense_threshold=dense_threshold,
        )
        method = "dmrg_x" if len(target_list) == 1 else "mtdmrg_x"
        results = [
            _build_state_result(
                hamiltonian,
                psi_k,
                energy_shifted=float(ev_k),
                trunc_err=trunc_err,
                converged=conv,
                info={**info, "method": method},
            )
            for psi_k, ev_k in zip(states_mps, evals, strict=True)
        ]
        return results[0] if single_input else _package_spectrum(results, method=method, info=info)

    n_req = 1 if n_states is None else int(n_states)
    if n_req < 1:
        raise ValueError(f"n_states must be >= 1, got {n_req}")
    if n_req > hilbert_dim:
        raise ValueError(f"n_states={n_req} exceeds total Hilbert dimension {hilbert_dim}")

    if n_req > 1 and multitarget:
        _validate_mtmps_unused_kwargs(
            mode_label="multitarget",
            init_state=init_state,
            two_site=two_site,
            mixer=mixer,
            tol_entropy=tol_entropy,
            backend=backend,
            orthogonal_to=orthogonal_to,
        )
        states_mps, evals, trunc_err, conv, info = run_mtmps_dmrg(
            hamiltonian,
            mode="lowest",
            n_states=n_req,
            max_bond_dim=max_bond_dim,
            svd_min=svd_min,
            max_sweeps=max_sweeps,
            tol_energy=tol_energy,
            dense_threshold=dense_threshold,
        )
        results = [
            _build_state_result(
                hamiltonian,
                psi_k,
                energy_shifted=float(ev_k),
                trunc_err=trunc_err,
                converged=conv,
                info={**info, "method": "mtdmrg"},
            )
            for psi_k, ev_k in zip(states_mps, evals, strict=True)
        ]
        return _package_spectrum(results, method="mtdmrg", info=info)

    if init_state is not None:
        _validate_state_matches_mpo(init_state, hamiltonian, "init_state")

    orth_mps = _prepare_orthogonal_mps(hamiltonian, orthogonal_to, n_req, hilbert_dim)
    use_two_site = False if two_site is None else bool(two_site)
    use_mixer = True if mixer is None else bool(mixer)
    tol_ent = 1e-6 if tol_entropy is None else float(tol_entropy)
    eng = get_backend(backend)

    found: list[StateResult] = []
    for k in range(n_req):
        seed_k: MPS | None = (
            init_state
            if (k == 0 and init_state is not None)
            else (
                None
                if (k == 0 and not orth_mps)
                else _make_excited_seed(hamiltonian, len(orth_mps))
            )
        )
        psi_k, e_k, trunc_k, conv_k, info_k = eng.ground_state(
            hamiltonian,
            init_state=seed_k,
            max_bond_dim=max_bond_dim,
            svd_min=svd_min,
            max_sweeps=max_sweeps,
            tol_energy=tol_energy,
            tol_entropy=tol_ent,
            two_site=True if orth_mps else use_two_site,
            mixer=use_mixer,
            orthogonal_to=orth_mps if orth_mps else None,
        )
        found.append(
            _build_state_result(
                hamiltonian,
                psi_k,
                energy_shifted=e_k,
                trunc_err=trunc_k,
                converged=conv_k,
                info=info_k,
            )
        )
        orth_mps.append(psi_k)
    if n_req == 1:
        return found[0]
    return _package_spectrum(found, method="dmrg_orth", info={"backend": eng.name})
