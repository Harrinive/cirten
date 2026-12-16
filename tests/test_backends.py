"""Unit tests for ``cirten.backends`` (SolverBackend protocol, mock backend seam, TenPyBackend)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from cirten.backends import SolverBackend, TenPyBackend, get_backend
from cirten.backends.tenpy import (
    _is_triangular_automaton_mpo,
    from_tenpy_mps,
    to_tenpy_mpo,
    to_tenpy_mps,
)
from cirten.dmrg import dmrg
from cirten.ed import exact_diag
from cirten.mpo import MPO, MPOBuilder
from cirten.mps import MPS
from cirten.results import StateResult
from cirten.site import Site
from cirten.tdvp import tdvp


class _MockExactBackend:
    """Minimal custom SolverBackend exercising the v2 GPU/backend seam without TeNPy."""

    @property
    def name(self) -> str:
        return "mock_exact"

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
        spec = exact_diag(hamiltonian, n_states=(len(orthogonal_to or []) + 1))
        idx = len(orthogonal_to or [])
        st = spec.states[idx]
        return st.psi, st.energy_shifted, 0.0, True, {"backend": self.name}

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
        from scipy.linalg import expm

        h_mat = hamiltonian.to_dense_matrix(include_offset=False) - energy_shift * np.eye(
            int(np.prod(hamiltonian.dims))
        )
        u_step = expm(-1j * energy_scale * dt * h_mat)
        vec = init_state.to_statevector().astype(np.complex128)
        psi_cur = MPS.from_statevector(hamiltonian.sites, vec, normalize=False)
        if on_step is not None:
            on_step(0, psi_cur)
        for s in range(1, n_steps + 1):
            vec = u_step @ vec
            psi_cur = MPS.from_statevector(hamiltonian.sites, vec, normalize=False)
            if on_step is not None:
                on_step(s, psi_cur)
        return psi_cur, {
            "backend": self.name,
            "max_bond_dim": psi_cur.max_bond_dim,
            "norm_drift": 0.0,
            "truncation_error": 0.0,
        }


def _assert_no_tenpy_types(obj: Any, seen: set[int] | None = None) -> None:
    """Recursively verify that no public OR private attribute exposes any ``tenpy`` type."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    mod = type(obj).__module__
    assert not mod.startswith("tenpy"), f"Leaked tenpy type {type(obj)} on object"
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_tenpy_types(item, seen)
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_tenpy_types(v, seen)
    elif hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            _assert_no_tenpy_types(v, seen)


@pytest.mark.unit
def test_solver_backend_protocol_and_mock_dispatch() -> None:
    """Pattern F+D: custom SolverBackend satisfies Protocol, plugs into dmrg & tdvp, validates errors."""
    mock = _MockExactBackend()
    assert isinstance(mock, SolverBackend)
    assert isinstance(TenPyBackend(), SolverBackend)
    assert get_backend("tenpy").name == "tenpy"
    assert get_backend(mock) is mock

    sites = [Site.spin(0.5) for _ in range(3)]
    h = (
        MPOBuilder(sites)
        .add_bilinear(np.diag([1.0, 1.0], 1), "Z", coeff=-1.0)
        .add_local(0, "X", -0.8)
        .add_local(1, "X", -0.8)
        .add_local(2, "X", -0.8)
        .build()
    )
    res_mock = dmrg(h, backend=mock)
    res_tenpy = dmrg(h, backend="tenpy")
    assert isinstance(res_mock, StateResult) and isinstance(res_tenpy, StateResult)
    assert res_mock.energy == pytest.approx(res_tenpy.energy, abs=1e-11)
    assert res_mock.info["backend"] == "mock_exact"

    psi0 = MPS.from_product(sites, [0, 0, 0])
    times = np.linspace(0.0, 0.5, 11)
    z0 = MPOBuilder(sites).add_local(0, "Z").build()
    r_mock = tdvp(h, psi0, times, observables={"z0": z0}, backend=mock)
    r_tenpy = tdvp(h, psi0, times, observables={"z0": z0}, backend="tenpy")
    assert np.allclose(r_mock.expectations["z0"], r_tenpy.expectations["z0"], atol=1e-5)

    with pytest.raises(ValueError):
        get_backend("nonexistent_backend")
    with pytest.raises(TypeError):
        get_backend(123)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_tenpy_conversion_roundtrip_shift_and_zero_leakage(
    rng: np.random.Generator, use_complex: bool
) -> None:
    """Pattern A+D+E: MPS/MPO <-> TeNPy round-trip preserves phase/norm, shifts work, zero leakage."""
    sites = [Site.spin(0.5), Site.boson(3), Site.spin(0.5)]
    vec = rng.normal(size=12)
    if use_complex:
        vec = vec + 1j * rng.normal(size=12)
    vec = 2.5 * (vec / np.linalg.norm(vec))
    psi = MPS.from_statevector(sites, vec, normalize=False)

    h_raw = (
        MPOBuilder(sites)
        .add_local(0, "Z", 0.5)
        .add_local(1, "n", 1.0)
        .add_local(2, "Y" if use_complex else "X", 0.4)
        .add_string([(0, "X"), (1, "x"), (2, "Z")], coeff=0.3)
        .build(compress=False)
    )
    h_cmp = h_raw.compress()

    # Check triangular detection on raw vs compressed & permuted non-triangular tensors
    assert _is_triangular_automaton_mpo(h_raw.to_dense_tensors()) is True
    assert _is_triangular_automaton_mpo(h_cmp.to_dense_tensors()) is False
    bad_w = [w.copy() for w in h_raw.to_dense_tensors()]
    bad_w[1][-1, 0] = np.eye(3)  # violates bottom-row zero pattern
    assert _is_triangular_automaton_mpo(bad_w) is False

    # Verify to_tenpy_mpo(energy_shift=...) on both triangular and compressed branches
    shift = 1.75
    psi_unit = psi.copy().canonicalize(center=0, normalize=True)
    e_ref = float(np.real(h_raw.expectation(psi_unit, include_offset=False))) - shift
    for h_obj, expect_tri in ((h_raw, True), (h_cmp, False)):
        tsites, tmpo, _, is_tri = to_tenpy_mpo(h_obj, force_complex=use_complex, energy_shift=shift)
        assert is_tri is expect_tri
        tpsi = to_tenpy_mps(psi_unit, tsites, force_complex=use_complex)
        assert float(np.real(tmpo.expectation_value(tpsi))) == pytest.approx(e_ref, abs=1e-12)

    # Exact MPS round-trip preserving norm and relative statevector up to global phase
    tsites, _, _, _ = to_tenpy_mpo(h_raw, force_complex=use_complex)
    tpsi = to_tenpy_mps(psi, tsites, force_complex=use_complex)
    psi_back = from_tenpy_mps(tpsi, tuple(sites), normalize=False, scale=psi.norm)
    assert psi_back.norm == pytest.approx(2.5, abs=1e-13)
    v_back = psi_back.to_statevector()
    # Align global phase and check full vector match
    phase = np.vdot(vec, v_back) / abs(np.vdot(vec, v_back))
    assert np.allclose(v_back / phase, vec, atol=1e-12)

    res = dmrg(h_raw, max_bond_dim=16)
    _assert_no_tenpy_types(res)
    _assert_no_tenpy_types(res.psi)
