"""Unit & integration tests for ``cirten.interop`` (scqubits, QuTiP 5, dynamiqs, ModelBackend)."""

from __future__ import annotations

import subprocess
import sys
import types

import numpy as np
import pytest

from cirten.dmrg import dmrg
from cirten.ed import exact_diag
from cirten.interop import as_model_backend, from_qutip, from_scqubits, to_dynamiqs, to_qutip
from cirten.mpo import MPO, MPOBuilder
from cirten.mps import MPS
from cirten.results import SpectrumResult, StateResult
from cirten.site import Site


@pytest.mark.unit
def test_interop_imports_are_strictly_lazy() -> None:
    """Pattern D: importing cirten and cirten.interop must not import tenpy, scqubits, qutip, or dynamiqs."""
    code = (
        "import sys, cirten, cirten.interop; "
        "bad = [m for m in ('tenpy', 'scqubits', 'qutip', 'dynamiqs') if m in sys.modules]; "
        "assert not bad, f'Eagerly imported: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.integration
@pytest.mark.parametrize("shift_ground", [False, True])
def test_from_scqubits_hilbertspace_circuit_and_dmrg_orth_regression(shift_ground: bool) -> None:
    """Pattern E+F: scqubits HilbertSpace, native==truncated dim, const precedence, Circuit, & orth DMRG."""
    scq = pytest.importorskip("scqubits")

    fl = scq.Fluxonium(EJ=8.9, EC=2.5, EL=0.5, flux=0.42, cutoff=40, truncated_dim=5)
    # Transmon with ncut=3 (native dim 2*3+1=7 == truncated_dim=7) tests native-basis rotation
    tr_full = scq.Transmon(EJ=15.0, EC=0.3, ng=0.1, ncut=3, truncated_dim=7)
    osc = scq.Oscillator(E_osc=5.5, l_osc=1.0, truncated_dim=3)
    osc_no_l = scq.Oscillator(E_osc=5.5, truncated_dim=3)

    s_fl = from_scqubits(fl)
    assert isinstance(s_fl, Site) and s_fl.dim == 5
    evals_fl, evecs_fl = fl.eigensys(evals_count=5)
    assert s_fl.evals is not None and np.allclose(s_fl.evals, evals_fl, atol=1e-12)
    assert np.allclose(
        s_fl.op("phi"), fl.phi_operator(energy_esys=(evals_fl, evecs_fl)), atol=1e-12
    )

    s_osc_nl = from_scqubits(osc_no_l)
    assert isinstance(s_osc_nl, Site) and s_osc_nl.has_op("a") and not s_osc_nl.has_op("phi")

    # Composite HilbertSpace exercising complex g, raw ndarray native op, const precedence, powers, cos/sin/exp
    hs = scq.HilbertSpace([fl, tr_full, osc])
    hs.add_interaction(
        g=0.06 * np.exp(0.3j), op1=fl.n_operator, op2=osc.annihilation_operator, add_hc=True
    )
    hs.add_interaction(g=0.03, op1=(tr_full.n_operator(), tr_full), op2=fl.n_operator)
    hs.add_interaction(
        expr="c1 * n_fl * n_tr + 0.02 * cos(0.3 * phi_fl - 0.2 * phi_osc + 0.1) + 0.005 * (n_fl**2)",
        op1=("n_fl", fl.n_operator),
        op2=("n_tr", tr_full.n_operator),
        op3=("phi_fl", fl.phi_operator),
        op4=("phi_osc", osc.phi_operator),
        const={"c1": 0.04},
    )

    esys_dict = {
        i: s.eigensys(evals_count=s.truncated_dim) for i, s in enumerate(hs.subsystem_list)
    }
    h_scq = hs.hamiltonian(bare_esys=esys_dict).full()

    mpo = from_scqubits(hs, shift_ground_energy=shift_ground)
    assert isinstance(mpo, MPO)
    h_mpo = mpo.to_dense_matrix(include_offset=True)
    evals_scq = np.linalg.eigvalsh(0.5 * (h_scq + h_scq.conj().T))
    evals_mpo = np.linalg.eigvalsh(0.5 * (h_mpo + h_mpo.conj().T))
    assert np.allclose(evals_mpo, evals_scq, atol=1e-11)

    # Regression: default orthogonalized DMRG (multitarget=False) on shifted/unshifted complex cQED MPO
    sp_orth = dmrg(mpo, n_states=4, max_bond_dim=20, multitarget=False)
    assert isinstance(sp_orth, SpectrumResult)
    assert np.allclose(sp_orth.energies, evals_scq[:4], atol=1e-8)
    for i in range(4):
        for j in range(i + 1, 4):
            assert abs(sp_orth.states[i].psi.overlap(sp_orth.states[j].psi)) < 1e-6

    # Reject silently ignored truncated_dim on HilbertSpace
    with pytest.raises(ValueError, match="truncated_dim"):
        from_scqubits(hs, truncated_dim=3)

    # Non-hierarchical scqubits.Circuit exposes dynamic *_operator methods on Site
    if not shift_ground:
        yaml_str = """
branches:
- [JJ, 1, 0, EJ = 10, ECJ = 2.0]
- [L, 1, 0, EL = 0.5]
"""
        circ = scq.Circuit.from_yaml_string(yaml_str, ext_basis="harmonic")
        circ.cutoff_ext_1 = 12
        s_circ = from_scqubits(circ, truncated_dim=4)
        assert isinstance(s_circ, Site) and s_circ.dim == 4
        assert s_circ.has_op("Q1") or s_circ.has_op("a1")


@pytest.mark.integration
def test_qutip_roundtrip_dense_sparse_and_error_guards(rng: np.random.Generator) -> None:
    """Pattern A+E+D: to_qutip <-> from_qutip works on CSR/Dia sparse Qobjs, real/complex, & L=1."""
    qt = pytest.importorskip("qutip")

    # Regression: ordinary sparse QuTiP 5 Qobjs (destroy, tensor, rand_herm)
    op_sparse = qt.tensor(qt.destroy(3), qt.sigmax())
    mpo_sp = from_qutip(op_sparse)
    assert isinstance(mpo_sp, MPO)
    assert mpo_sp.dtype == np.float64  # real sparse operator stays float64!
    assert np.allclose(mpo_sp.to_dense_matrix(), op_sparse.full(), atol=1e-13)

    op_rand = qt.rand_herm(6, seed=7)
    op_rand.dims = [[2, 3], [2, 3]]
    mpo_rand = from_qutip(op_rand)
    assert isinstance(mpo_rand, MPO)
    assert np.allclose(mpo_rand.to_dense_matrix(), op_rand.full(), atol=1e-12)

    # Composite complex unnormalized MPS & MPO round-trip
    sites = [Site.spin(0.5), Site.boson(3), Site.spin(0.5)]
    vec = (rng.normal(size=12) + 1j * rng.normal(size=12)) * 1.7
    psi = MPS.from_statevector(sites, vec, normalize=False)
    q_ket = to_qutip(psi)
    assert isinstance(q_ket, qt.Qobj) and q_ket.isket and q_ket.dims == [[2, 3, 2], [1]]

    psi_back = from_qutip(q_ket, sites=sites)
    assert isinstance(psi_back, MPS)
    assert psi_back.norm == pytest.approx(psi.norm, abs=1e-12)
    assert np.allclose(psi_back.to_statevector(), vec, atol=1e-12)

    # Bra and superoperator rejection, and ValueError on max_dim cap
    with pytest.raises(ValueError, match="Unsupported Qobj type"):
        from_qutip(q_ket.dag())
    with pytest.raises(ValueError, match="Unsupported Qobj type"):
        from_qutip(qt.spre(qt.sigmax()))
    with pytest.raises(ValueError, match="exceeds max_dim"):
        to_qutip(psi, max_dim=4)


@pytest.mark.unit
def test_to_dynamiqs_manifold_projection_validation_and_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pattern E+D: to_dynamiqs validates orthonormality/Hermiticity, uses uniform offsets, wraps QArray."""
    sites = [Site.boson(3), Site.boson(3)]
    h = (
        MPOBuilder(sites)
        .add_local(0, "n", 5.0)
        .add_local(0, "n2", -0.15)
        .add_local(1, "n", 5.25)
        .add_local(1, "n2", -0.15)
        .add_bilinear(np.array([[0.0, 0.04], [0.0, 0.0]]), "adag", "a", add_hc=True)
        .build(energy_offset=1.0)
    )
    drive_mpo = MPOBuilder(sites).add_local(0, "x", 1.0).build(energy_offset=0.5)
    spec = exact_diag(h, n_states=4)
    proj = to_dynamiqs(
        spec,
        h,
        drive_ops={"x0_mpo": drive_mpo, "x0_lin": ([1.0, 0.0], ["x", "x"])},
        unit_scale=2.0 * np.pi,
        include_offset=False,
        as_array=True,
    )
    assert proj["dims"] == (4,)
    assert np.allclose(proj["H0"], np.diag(2.0 * np.pi * spec.energies_shifted), atol=1e-11)
    # With include_offset=False, MPO drive omits its 0.5 offset and matches x0_lin identically!
    assert np.allclose(proj["drive_ops"]["x0_mpo"], proj["drive_ops"]["x0_lin"], atol=1e-12)

    # Validation guards: non-orthonormal states & non-Hermitian H rejected
    scaled = MPS.from_statevector(sites, 2.0 * spec.states[0].psi.to_statevector(), normalize=False)
    with pytest.raises(ValueError, match="orthonormal"):
        to_dynamiqs([scaled, spec.states[1].psi], h, as_array=True)
    h_nh = MPOBuilder(sites).add_local(0, "adag", 1.0).build()
    with pytest.raises(ValueError, match="Hermitian"):
        to_dynamiqs(spec, h_nh, as_array=True)

    # Exercise as_array=False wrapper path with a lightweight mock dynamiqs module
    fake_dq = types.ModuleType("dynamiqs")
    fake_dq.asqarray = lambda arr, dims=None: {"array": np.asarray(arr), "dims": dims}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "dynamiqs", fake_dq)
    wrapped = to_dynamiqs(spec, h, drive_ops={"x0": drive_mpo}, as_array=False)
    assert wrapped["H0"]["dims"] == (4,)
    assert np.allclose(wrapped["H0"]["array"], np.diag(2.0 * np.pi * spec.energies), atol=1e-11)


@pytest.mark.unit
def test_as_model_backend_bias_sweep_default_dmrg_and_guards() -> None:
    """Pattern D+E+F: CirtenModelBackend works with default dmrg (not just multitarget), copies, & guards."""
    sites = [Site.spin(0.5), Site.spin(0.5), Site.spin(0.5)]

    def factory(bias: dict[str, float]) -> MPO:
        hx = float(bias.get("hx", 0.5))
        return (
            MPOBuilder(sites)
            .add_bilinear(np.diag([1.0, 1.0], 1), "Z", coeff=-0.8)
            .add_local(0, "X", -hx)
            .add_local(1, "X", -hx)
            .add_local(2, "X", -hx)
            .build(energy_offset=2.0)
        )

    # Default dmrg path (multitarget=False!) with near-zero / positive spectrum
    mb = as_model_backend(
        factory, initial_bias={"hx": 0.4}, method="dmrg", solver_kwargs={"max_bond_dim": 12}
    )
    assert mb.subsystem_dims == (2, 2, 2)
    assert mb.dimension == 8

    evals_a, evecs_a = mb.eigensys(4)
    ed_a = exact_diag(factory({"hx": 0.4}), n_states=4)
    assert np.allclose(evals_a, ed_a.energies, atol=1e-9)
    assert np.allclose(evecs_a.conj().T @ evecs_a, np.eye(4), atol=1e-9)

    mb_copy = mb.copy()
    mb.apply_bias({"hx": 1.2})
    assert mb_copy.bias["hx"] == pytest.approx(0.4)
    assert np.allclose(
        mb.eigenvals(4), exact_diag(factory({"hx": 1.2}), n_states=4).energies, atol=1e-9
    )
    assert np.allclose(mb_copy.eigenvals(4), ed_a.energies, atol=1e-9)

    # Validation guards: n_states in solver_kwargs, static apply_bias, n > dimension, max_dense_dim
    with pytest.raises(ValueError, match="n_states"):
        as_model_backend(factory, solver_kwargs={"n_states": 2})
    static_mb = as_model_backend(factory({"hx": 0.4}), method="ed", max_dense_dim=4)
    with pytest.raises(ValueError, match="static MPO"):
        static_mb.apply_bias({"hx": 0.9})
    with pytest.raises(ValueError, match="exceeds total Hilbert dimension"):
        static_mb.eigenvals(9)
    with pytest.raises(ValueError, match="exceeds max_dense_dim"):
        static_mb.eigensys(2)
    assert isinstance(static_mb.spectrum(1).states[0], StateResult)
