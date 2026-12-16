"""Unit tests for ``cirten.excitations`` and ``cirten._krylov`` (QEA, Krylov, Block Lanczos)."""

from __future__ import annotations

import numpy as np
import pytest

from cirten._krylov import block_lanczos, lanczos_spectral
from cirten.dmrg import dmrg
from cirten.ed import exact_diag
from cirten.excitations import TangentSpace, tangent_excitations
from cirten.mpo import MPO, MPOBuilder
from cirten.results import StateResult
from cirten.site import Site


def _make_chain(n: int, *, use_complex: bool, energy_offset: float = 0.0) -> MPO:
    sites = [Site.spin(0.5) for _ in range(n)]
    j = np.diag(np.ones(n - 1), k=1) if n > 1 else np.zeros((1, 1))
    b = MPOBuilder(sites)
    if n > 1:
        b.add_bilinear(j, "Z", coeff=-1.0)
    for i in range(n):
        b.add_local(i, "X", coeff=-1.8)
        if use_complex:
            b.add_local(i, "Y", coeff=0.35)
    return b.build(energy_offset=energy_offset)


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_tangent_space_truncated_dense_oracle_and_ed_match(
    rng: np.random.Generator, use_complex: bool
) -> None:
    """Pattern E+C: truncated chi=2 L=6 dense V^H (H-E0) V oracle + saturated L=4 full ED match."""
    # 1) Truncated ground state (L=6, max_bond_dim=2) vs explicit dense tangent projection V^H (H-E0) V
    h6 = _make_chain(6, use_complex=use_complex, energy_offset=2.25)
    gs6 = dmrg(h6, max_bond_dim=2, max_sweeps=15)
    assert isinstance(gs6, StateResult)
    ts6 = TangentSpace(h6, gs6)
    assert ts6.ground_energy == pytest.approx(ts6.ground_energy_shifted + 2.25, abs=1e-13)

    # Assemble dense basis V (2^6 x dim) via exact ts6.to_mps(e_k)
    v_cols = np.column_stack(
        [
            ts6.to_mps(np.eye(ts6.dim)[:, k], normalize=False).to_statevector()
            for k in range(ts6.dim)
        ]
    )
    assert np.allclose(v_cols.conj().T @ v_cols, np.eye(ts6.dim), atol=1e-12)
    h6_mat = h6.to_dense_matrix(include_offset=False)
    h_eff_dense = v_cols.conj().T @ (h6_mat - ts6.ground_energy_shifted * np.eye(64)) @ v_cols
    # Compare matrix-free matvec directly against dense V^H (H - E0) V
    h_eff_mv = np.column_stack([ts6.matvec(np.eye(ts6.dim)[:, k]) for k in range(ts6.dim)])
    assert np.allclose(h_eff_mv, h_eff_dense, atol=1e-11)

    # Probe projection exact variance identity: ||v||^2 == <G|(O - <O>)^2|G>
    coeffs = np.array([1.0, -0.5, 0.3, 0.8, -0.2, 0.4])
    op_name = "Y" if use_complex else "Z"
    v_probe, norm_sq = ts6.project_linear_operator(coeffs, [op_name] * 6)
    o_mpo = MPOBuilder(h6.sites)
    for i, c in enumerate(coeffs):
        o_mpo.add_local(i, op_name, coeff=c)
    assert norm_sq == pytest.approx(o_mpo.build().variance(gs6.psi), rel=1e-11, abs=1e-12)
    assert np.real(np.vdot(v_probe, v_probe)) == pytest.approx(norm_sq, rel=1e-13)

    # 2) Saturated L=4 chain: ALL ts.dim excitation energies match full ED to machine precision
    h4 = _make_chain(4, use_complex=use_complex, energy_offset=-1.5)
    gs4 = dmrg(h4, max_bond_dim=16)
    assert isinstance(gs4, StateResult)
    ts4 = TangentSpace(h4, gs4)
    ed4 = exact_diag(h4, n_states=16)
    qea4 = ts4.solve(n_excitations=ts4.dim, compute_variance=True)
    assert qea4.n_states == 15
    assert np.allclose(qea4.excitation_energies, ed4.excitation_energies[1:], atol=1e-10)
    assert np.allclose(qea4.energies, ed4.energies[1:], atol=1e-10)
    for st in qea4.states:
        assert abs(gs4.psi.overlap(st.psi)) < 1e-12
        assert st.variance < 1e-10


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_krylov_and_block_lanczos_exact_ritz_residuals(use_complex: bool) -> None:
    """Pattern C+D: single-vector Krylov, Block Lanczos, convergence flags, and deflation."""
    h = _make_chain(5, use_complex=use_complex, energy_offset=0.75)
    gs = dmrg(h, max_bond_dim=16)
    assert isinstance(gs, StateResult)
    ts = TangentSpace(h, gs)

    # Single-vector Krylov spectral decomposition
    c0 = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    v0, norm0_sq = ts.project_linear_operator(c0, ["Z"] * 5)
    kry = ts.krylov_spectral(v0, n_steps=12)
    assert np.sum(kry["weights"]) == pytest.approx(norm0_sq, rel=1e-12)
    for k in range(len(kry["omegas"])):
        ritz_vec = kry["Q_basis"] @ kry["evecs_T"][:, k]
        exact_res = float(np.linalg.norm(ts.matvec(ritz_vec) - kry["omegas"][k] * ritz_vec))
        assert kry["ritz_residuals"][k] == pytest.approx(exact_res, rel=1e-9, abs=1e-10)

    # Multi-round deflated Block Lanczos with linear combination & zero vector
    seeds = []
    for site_i in range(3):
        c = np.zeros(5)
        c[site_i] = 1.0
        v, _ = ts.project_linear_operator(c, ["Z"] * 5)
        seeds.append(v)
    seeds.append(2.0 * seeds[0] - 0.5 * seeds[1])  # linearly dependent -> must deflate!
    seeds.append(np.zeros_like(seeds[0]))  # exact zero -> must deflate!

    blk = ts.block_lanczos(seeds, n_rounds=5, min_rounds=2, target_mode="low_energy", freq_max=10.0)
    assert blk["n_seed"] == 3
    for k in range(len(blk["omegas"])):
        v_k = blk["Q_basis"] @ blk["evecs_sub"][:, k]
        exact_res = float(np.linalg.norm(ts.matvec(v_k) - blk["omegas"][k] * v_k))
        assert blk["ritz_residuals"][k] == pytest.approx(exact_res, rel=1e-9, abs=1e-10)

    # Public API tangent_excitations: converged reflects actual residual vs tol, seed_weights attached
    probes = [(np.eye(5)[i], ["Z"] * 5) for i in range(5)]
    spec = tangent_excitations(
        h,
        gs,
        n_excitations=4,
        probes=probes,
        n_rounds=6,
        tol=1e-3,
        target_mode="low_energy",
        freq_max=10.0,
    )
    assert spec.n_states == 4
    assert spec.ritz_residuals is not None
    assert "seed_weights" in spec.info
    for st in spec.states:
        assert st.ritz_residual is not None
        assert st.converged == (st.ritz_residual <= 1e-3)
    ed = exact_diag(h, n_states=3)
    assert spec.excitation_energies[0] == pytest.approx(ed.excitation_energies[1], abs=1e-6)


@pytest.mark.unit
def test_qea_l1_and_error_guards() -> None:
    """Pattern D+E: L=1 QEA matches exact gap, complex-to-real casts and zero probes raise."""
    h1 = _make_chain(1, use_complex=False, energy_offset=3.0)
    gs1 = dmrg(h1)
    assert isinstance(gs1, StateResult)
    qea1 = tangent_excitations(h1, gs1, n_excitations=1)
    ed1 = exact_diag(h1, n_states=2)
    assert qea1.n_states == 1
    assert qea1.excitation_energies[0] == pytest.approx(ed1.excitation_energies[1], abs=1e-12)
    assert qea1.energies[0] == pytest.approx(ed1.energies[1], abs=1e-12)

    ts1 = TangentSpace(h1, gs1)
    with pytest.raises(TypeError, match="Complex"):
        ts1.unpack_site_tensors(np.array([1.0 + 1j]))
    with pytest.raises(TypeError, match="Complex"):
        lanczos_spectral(ts1.matvec, ts1.dim, ts1.dtype, np.array([1.0 + 1j]))
    with pytest.raises(TypeError, match="Complex"):
        block_lanczos(ts1.matvec, ts1.dim, ts1.dtype, [np.array([1.0 + 1j])])
    with pytest.raises(ValueError, match="zero connected norm"):
        tangent_excitations(h1, gs1, probes=[(np.array([0.0]), ["Z"])])
