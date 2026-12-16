"""Unit tests for ``cirten.dmrg`` covering DMRG, MTDMRG, DMRG-X, and MTDMRG-X."""

from __future__ import annotations

import numpy as np
import pytest

from cirten.dmrg import dmrg
from cirten.ed import exact_diag
from cirten.mpo import MPO, MPOBuilder
from cirten.mps import MPS
from cirten.results import SpectrumResult, StateResult
from cirten.site import Site


def _build_spin_chain(
    n: int, *, complex_field: bool = False, compress: bool = False, energy_offset: float = 0.5
) -> MPO:
    sites = [Site.spin(0.5) for _ in range(n)]
    j = np.diag(np.ones(n - 1), k=1) if n > 1 else np.zeros((1, 1))
    b = MPOBuilder(sites)
    if n > 1:
        b.add_bilinear(j, "X", coeff=0.5)
        b.add_bilinear(j, "Y", coeff=0.5)
        b.add_bilinear(j, "Z", coeff=0.8)
    for i in range(n):
        b.add_local(i, "Z", coeff=0.15 * (i + 1))
        if complex_field:
            b.add_local(i, "Y", coeff=0.2)
        else:
            b.add_local(i, "X", coeff=0.25)
    return b.build(compress=compress, energy_offset=energy_offset)


@pytest.mark.unit
@pytest.mark.parametrize("two_site", [False, True])
@pytest.mark.parametrize("complex_field", [False, True])
@pytest.mark.parametrize("compress", [False, True])
def test_dmrg_ground_state_matches_ed(two_site: bool, complex_field: bool, compress: bool) -> None:
    """Pattern E+F: 1-site 3S and 2-site DMRG match exact_diag on real/complex & raw/compressed MPO."""
    h = _build_spin_chain(4, complex_field=complex_field, compress=compress)
    ed = exact_diag(h, n_states=2)
    res = dmrg(h, max_bond_dim=16, two_site=two_site)
    assert isinstance(res, StateResult)
    assert res.energy == pytest.approx(ed.energies[0], abs=1e-10)
    assert res.variance < 1e-11
    assert abs(res.psi.overlap(ed.states[0].psi)) == pytest.approx(1.0, abs=1e-9)
    assert res.converged


@pytest.mark.unit
@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("complex_field", [False, True])
def test_dmrg_l2_all_paths_match_ed(compress: bool, complex_field: bool) -> None:
    """Pattern E+F: L=2 works cleanly on 1-site, 2-site, orthogonalized, MTDMRG, and DMRG-X."""
    h = _build_spin_chain(2, complex_field=complex_field, compress=compress, energy_offset=1.25)
    ed = exact_diag(h, n_states=4)

    for two_site in (False, True):
        gs = dmrg(h, max_bond_dim=8, two_site=two_site)
        assert isinstance(gs, StateResult)
        assert gs.energy == pytest.approx(ed.energies[0], abs=1e-11)
        assert gs.variance < 1e-12

    for mt in (False, True):
        sp = dmrg(h, n_states=3, max_bond_dim=8, multitarget=mt)
        assert isinstance(sp, SpectrumResult)
        assert np.allclose(sp.energies, ed.energies[:3], atol=1e-10)
        assert np.all(sp.variances < 1e-11)

    tx = dmrg(h, targets=[1, 0], max_bond_dim=8)
    assert isinstance(tx, StateResult)
    assert tx.variance < 1e-12


@pytest.mark.unit
@pytest.mark.parametrize("multitarget", [False, True])
@pytest.mark.parametrize("dense_threshold", [512, 4])
def test_dmrg_lowest_k_orthogonalized_and_multitarget_match_ed(
    multitarget: bool, dense_threshold: int
) -> None:
    """Pattern E+F: lowest-K orthogonalized DMRG and simultaneous MTDMRG (dense & Block Lanczos) match ED."""
    h = _build_spin_chain(4, complex_field=False)
    ed = exact_diag(h, n_states=4)
    spec = dmrg(
        h, n_states=4, max_bond_dim=24, multitarget=multitarget, dense_threshold=dense_threshold
    )
    assert isinstance(spec, SpectrumResult)
    assert spec.n_states == 4
    assert np.allclose(spec.energies, ed.energies, atol=1e-9)
    assert np.all(spec.variances < 1e-10)
    for i in range(4):
        for j in range(4):
            ov = spec.states[i].psi.overlap(spec.states[j].psi)
            assert ov == pytest.approx(1.0 if i == j else 0.0, abs=1e-9)


@pytest.mark.unit
@pytest.mark.parametrize("dense_threshold", [512, 8])
@pytest.mark.parametrize("use_complex", [False, True])
def test_dmrg_x_interior_eigenstate_l5_matches_ed(dense_threshold: int, use_complex: bool) -> None:
    """Pattern E+F: DMRG-X (dense & Block Shift-Invert Davidson-X) nails interior L=5 eigenstates."""
    freqs = [4.7, 5.05, 5.35, 5.7, 6.0]
    sites = [Site.boson(3, name=f"q{i}") for i in range(5)]
    b = MPOBuilder(sites)
    for i, w in enumerate(freqs):
        b.add_local(i, "n", coeff=w)
        b.add_local(i, "n2", coeff=-0.12)
    phase = np.exp(0.25j) if use_complex else 1.0
    j = np.diag([0.05, 0.05, 0.05, 0.05], k=1) * phase
    b.add_bilinear(j, "adag", "a", add_hc=True)
    h = b.build(energy_offset=-2.5)

    ed = exact_diag(h, n_states=243)
    for cfg in ([1, 0, 1, 1, 0], [2, 0, 1, 0, 1]):
        target = MPS.from_product(sites, cfg)
        overlaps = [abs(target.overlap(st.psi)) ** 2 for st in ed.states]
        best_idx = int(np.argmax(overlaps))
        assert best_idx > 25

        res = dmrg(
            h, targets=target, max_bond_dim=16, max_sweeps=15, dense_threshold=dense_threshold
        )
        assert isinstance(res, StateResult)
        assert res.energy == pytest.approx(ed.energies[best_idx], abs=1e-9)
        assert res.energy_offset == pytest.approx(-2.5)
        assert res.variance < 1e-10
        assert abs(res.psi.overlap(ed.states[best_idx].psi)) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.unit
@pytest.mark.parametrize("dense_threshold", [512, 8])
@pytest.mark.parametrize("use_complex", [False, True])
def test_mtdmrg_x_resolves_exact_resonant_pair(dense_threshold: int, use_complex: bool) -> None:
    """Pattern E: MTDMRG-X resolves an exact resonant pair on dense & Davidson-X, real & complex."""
    sites = [Site.boson(3) for _ in range(3)]
    b = MPOBuilder(sites)
    for i, w in enumerate([4.3, 5.0, 5.0]):
        b.add_local(i, "n", coeff=w)
        b.add_local(i, "n2", coeff=-0.1)
    g12 = 0.05 * (np.exp(0.4j) if use_complex else 1.0)
    b.add_bilinear(
        np.array([[0.0, 0.02, 0.0], [0.0, 0.0, g12], [0.0, 0.0, 0.0]]), "adag", "a", add_hc=True
    )
    h = b.build(energy_offset=3.0)

    ed = exact_diag(h, n_states=27)
    t_a = MPS.from_product(sites, [1, 1, 0])
    t_b = MPS.from_product(sites, [1, 0, 1])
    scores = [abs(t_a.overlap(st.psi)) ** 2 + abs(t_b.overlap(st.psi)) ** 2 for st in ed.states]
    top2 = sorted(np.argsort(scores)[-2:].tolist())
    ref_energies = ed.energies[top2]

    spec = dmrg(
        h, targets=[t_a, t_b], max_bond_dim=16, max_sweeps=15, dense_threshold=dense_threshold
    )
    assert isinstance(spec, SpectrumResult)
    assert spec.n_states == 2
    assert np.allclose(spec.energies, ref_energies, atol=1e-8)
    assert np.all(spec.variances < 1e-10)
    assert abs(spec.states[0].psi.overlap(spec.states[1].psi)) < 1e-11


@pytest.mark.unit
def test_dmrg_l1_and_validation_guards() -> None:
    """Pattern D+B: L=1 exact unit-agnostic solve and strict validation of invalid inputs."""
    s1 = Site.spin(0.5)
    # Test huge energy scale (1e8) to verify unit-agnostic orthogonal-complement projection
    h1 = MPOBuilder([s1]).add_local(0, "Z", 1.5e8).add_local(0, "X", 0.5e8).build()
    sp1 = dmrg(h1, n_states=2)
    assert isinstance(sp1, SpectrumResult) and sp1.n_states == 2
    ref = np.hypot(1.5e8, 0.5e8)
    assert np.allclose(sp1.energies, [-ref, ref], rtol=1e-12)

    tx1 = dmrg(h1, targets=[0])
    assert isinstance(tx1, StateResult) and tx1.variance < 1e-10

    # Hilbert-dimension bounds and argument-consistency checks
    with pytest.raises(ValueError, match="exceeds total Hilbert dimension"):
        dmrg(h1, n_states=3)
    with pytest.raises(ValueError, match="exceeds total Hilbert dimension"):
        dmrg(h1, n_states=3, multitarget=True)
    with pytest.raises(ValueError, match="Number of targets"):
        dmrg(h1, targets=[[0], [1], [0]])
    with pytest.raises(ValueError, match="n_states must be >= 1"):
        dmrg(h1, n_states=0)

    # Non-Hermitian rejection
    h_nh = MPOBuilder([s1]).add_local(0, "Sp", 1.0).build()
    with pytest.raises(ValueError, match="Hermitian"):
        dmrg(h_nh)

    # Incompatible kwargs rejected (never silently ignored)
    h2 = _build_spin_chain(2)
    with pytest.raises(ValueError, match="Unsupported argument"):
        dmrg(h2, targets=[0, 1], two_site=True)
    with pytest.raises(ValueError, match="Unsupported argument"):
        dmrg(h2, n_states=2, multitarget=True, two_site=False)

    # Mismatched target/init_state dimensions and max_bond_dim too small for MTMPS
    wrong_mps = MPS.from_product([s1], [0])
    with pytest.raises(ValueError, match="does not match"):
        dmrg(h2, init_state=wrong_mps)
    with pytest.raises(ValueError, match="does not match"):
        dmrg(h2, targets=wrong_mps)
    with pytest.raises(ValueError, match="max_bond_dim is too small"):
        dmrg(h2, n_states=4, multitarget=True, max_bond_dim=1)
    with pytest.raises(ValueError, match="Unsupported argument"):
        dmrg(h2, targets=[0, 1], orthogonal_to=[MPS.from_product(h2.sites, [0, 0])])


@pytest.mark.unit
def test_dmrg_orthogonal_to_warm_start_and_positive_gap_shift() -> None:
    """Pattern E: dmrg(..., orthogonal_to=[g0]) matches exact_diag even with large positive E_1."""
    sites = [Site.boson(3) for _ in range(3)]
    b = MPOBuilder(sites)
    for i, w in enumerate((50.0, 52.0, 55.0)):
        b.add_local(i, "n", w)
        b.add_local(i, "n2", -0.2)
    j_mat = np.array([[0.0, 0.3, 0.0], [0.0, 0.0, 0.25], [0.0, 0.0, 0.0]])
    h = b.add_bilinear(j_mat, "adag", "a", add_hc=True).build()
    ed = exact_diag(h, n_states=4)
    g0 = dmrg(h, max_bond_dim=16)
    assert isinstance(g0, StateResult)
    assert g0.energy == pytest.approx(float(ed.energies[0]), abs=1e-10)
    # Warm-start excited states orthogonal to g0 (even with init_state at |0,0,0> having E_in << E_1)
    e1 = dmrg(h, n_states=1, orthogonal_to=[g0], init_state=g0.psi, max_bond_dim=16)
    assert isinstance(e1, StateResult)
    assert e1.converged
    assert abs(e1.psi.overlap(g0.psi)) < 1e-10
    assert e1.energy == pytest.approx(float(ed.energies[1]), abs=1e-8)
    exc = dmrg(h, n_states=2, orthogonal_to=[g0, e1], max_bond_dim=16)
    assert isinstance(exc, SpectrumResult)
    assert np.allclose(exc.energies, ed.energies[2:4], atol=1e-8)


@pytest.mark.unit
def test_mtdmrg_escapes_4body_stabilizer_saddle_point() -> None:
    """Pattern B+E: untargeted MTDMRG resolves exact 2-fold ground manifold of d=3 surface code."""
    sites = [Site.spin(0.5) for _ in range(9)]
    b = MPOBuilder(sites)
    for stab in ((0, 1, 3, 4), (4, 5, 7, 8), (1, 2), (6, 7)):
        b.add_string([(q, "X") for q in stab], coeff=-1.0)
    for stab in ((1, 2, 4, 5), (3, 4, 6, 7), (0, 3), (5, 8)):
        b.add_string([(q, "Z") for q in stab], coeff=-1.0)
    h = b.build(compress=True)
    sp = dmrg(h, n_states=2, multitarget=True, max_bond_dim=32, max_sweeps=25)
    assert isinstance(sp, SpectrumResult)
    assert np.allclose(sp.energies, [-8.0, -8.0], atol=1e-10)
    assert abs(sp.states[0].psi.overlap(sp.states[1].psi)) < 1e-10


@pytest.mark.unit
def test_block_davidson_x_projected_jd_interior_oracle() -> None:
    """Pattern E: preconditioned Refined-Ritz Jacobi-Davidson matches exact interior eigenpair."""
    from scipy.linalg import eigh_tridiagonal

    from cirten._krylov import block_davidson_x

    rng = np.random.default_rng(19)
    n = 600
    diag = np.linspace(0.0, 60.0, n)
    off = 0.04 * rng.standard_normal(n - 1)
    evals_ex, evecs_ex = eigh_tridiagonal(diag, off)
    idx = 300
    v_true = evecs_ex[:, idx]
    noise = rng.standard_normal(n)
    noise /= np.linalg.norm(noise)
    u0 = np.sqrt(0.92) * v_true + np.sqrt(0.08) * noise
    u0 /= np.linalg.norm(u0)

    def mv(v: np.ndarray) -> np.ndarray:
        out = diag * v
        out[:-1] += off * v[1:]
        out[1:] += off * v[:-1]
        return out

    se, sv = block_davidson_x(mv, n, u0[None, :], u0[None, :], np.dtype(np.float64), diag=diag)
    res = float(np.linalg.norm(mv(sv[0]) - se[0] * sv[0]))
    assert abs(float(se[0]) - float(evals_ex[idx])) < 1e-9
    assert res < 1e-8
    assert abs(float(sv[0] @ v_true)) ** 2 > 1.0 - 1e-10


@pytest.mark.unit
def test_block_davidson_x_multitarget_interior_cluster_oracle() -> None:
    """Pattern E: multi-target Refined-Ritz Jacobi-Davidson resolves interior near-degenerate pairs."""
    from scipy.linalg import eigh_tridiagonal

    from cirten._krylov import block_davidson_x

    rng = np.random.default_rng(29)
    n = 600
    diag = np.linspace(0.0, 60.0, n)
    # Create an interior near-degenerate resonant pair (indices 299, 300)
    diag[300] = diag[299] + 2e-3
    off = 0.04 * rng.standard_normal(n - 1)
    off[299] = 5e-3
    evals_ex, evecs_ex = eigh_tridiagonal(diag, off)

    def mv(v: np.ndarray) -> np.ndarray:
        out = diag * v
        out[:-1] += off * v[1:]
        out[1:] += off * v[:-1]
        return out

    # Bare site product states strongly hybridized into the interior doublet
    refs = np.zeros((2, n), dtype=np.float64)
    refs[0, 299] = 1.0
    refs[1, 300] = 1.0
    se, sv = block_davidson_x(mv, n, refs, refs.copy(), np.dtype(np.float64), diag=diag)
    order = np.argsort(se)
    se, sv = se[order], sv[order]
    assert np.allclose(se, evals_ex[299:301], atol=1e-9)
    for k in range(2):
        res = float(np.linalg.norm(mv(sv[k]) - se[k] * sv[k]))
        assert res < 1e-8
        assert abs(float(sv[k] @ evecs_ex[:, 299 + k])) ** 2 > 1.0 - 1e-10
    # Orthonormality of returned block
    assert np.allclose(sv @ sv.T, np.eye(2), atol=1e-12)
