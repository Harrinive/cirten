"""Unit tests for ``cirten.analysis`` (expectation, correlator, entropy, transitions, IPR, Hungarian, FWHT)."""

from __future__ import annotations

import numpy as np
import pytest

from cirten.analysis import (
    bare_overlaps,
    correlator,
    effective_pauli_hamiltonian,
    entanglement_entropy,
    expectation,
    match_bare_states,
    transition_elements,
)
from cirten.dmrg import dmrg
from cirten.ed import exact_diag
from cirten.mpo import MPOBuilder
from cirten.mps import MPS
from cirten.results import SpectrumResult
from cirten.site import Site


def _dense_single_site_op(dims: tuple[int, ...], site: int, op: np.ndarray) -> np.ndarray:
    mats = [np.eye(d, dtype=op.dtype) for d in dims]
    mats[site] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _dense_two_site_op(
    dims: tuple[int, ...], i: int, op_i: np.ndarray, j: int, op_j: np.ndarray
) -> np.ndarray:
    if i == j:
        return _dense_single_site_op(dims, i, op_i @ op_j)
    dtype = np.result_type(op_i.dtype, op_j.dtype)
    mats = [np.eye(d, dtype=dtype) for d in dims]
    mats[i] = op_i.astype(dtype)
    mats[j] = op_j.astype(dtype)
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
@pytest.mark.parametrize("norm_scale", [1.0, 2.3])
def test_expectation_and_correlator_match_dense_oracle(
    rng: np.random.Generator, use_complex: bool, norm_scale: float
) -> None:
    """Pattern E: expectation and full/paired/connected correlators match dense v^H O v on general states."""
    sites = [Site.spin(0.5), Site.boson(3), Site.spin(0.5), Site.spin(0.5)]
    dims = tuple(s.dim for s in sites)
    total = int(np.prod(dims))
    vec = rng.normal(size=total)
    if use_complex:
        vec = vec + 1j * rng.normal(size=total)
    vec = norm_scale * (vec / np.linalg.norm(vec))
    psi = MPS.from_statevector(sites, vec, normalize=False)

    ops = [
        sites[0].op("Y" if use_complex else "Z"),
        sites[1].op("n"),
        sites[2].op("X"),
        sites[3].op("Z"),
    ]
    exp_all = expectation(psi, ops)
    assert isinstance(exp_all, np.ndarray)
    ref_all = np.array(
        [np.vdot(vec, _dense_single_site_op(dims, i, ops[i]) @ vec) for i in range(4)]
    )
    assert np.allclose(exp_all, ref_all, atol=1e-12)
    assert expectation(psi, ops[1], site=1) == pytest.approx(ref_all[1], abs=1e-12)
    # Positional matching for reversed subset sites=[3, 2, 0]
    assert np.allclose(
        expectation(psi, [ops[3], ops[2], ops[0]], sites=[3, 2, 0]), ref_all[[3, 2, 0]], atol=1e-12
    )
    # Empty sites list returns empty array
    assert len(np.asarray(expectation(psi, "Z", sites=[]))) == 0

    # Non-integer site index rejected
    with pytest.raises(TypeError, match="integer"):
        expectation(psi, "Z", site=1.7)  # type: ignore[arg-type]

    h_mpo = (
        MPOBuilder(sites)
        .add_local(0, "Z", 0.7)
        .add_string([(0, "X"), (1, "x"), (3, "Z")], coeff=0.4)
        .build(energy_offset=3.5)
    )
    ref_mpo = np.vdot(vec, h_mpo.to_dense_matrix(include_offset=True) @ vec)
    assert expectation(psi, h_mpo) == pytest.approx(ref_mpo, abs=1e-11)

    ops_a = [sites[0].op("Sp"), sites[1].op("adag"), sites[2].op("Y"), sites[3].op("X")]
    ops_b = [sites[0].op("Sm"), sites[1].op("a"), sites[2].op("Z"), sites[3].op("Sm")]
    c_full = correlator(psi, ops_a, ops_b, connected=False)
    c_conn = correlator(psi, ops_a, ops_b, connected=True)
    ref_c = np.zeros((4, 4), dtype=np.complex128)
    ea = np.array([np.vdot(vec, _dense_single_site_op(dims, i, ops_a[i]) @ vec) for i in range(4)])
    eb = np.array([np.vdot(vec, _dense_single_site_op(dims, j, ops_b[j]) @ vec) for j in range(4)])
    for i in range(4):
        for j in range(4):
            ref_c[i, j] = np.vdot(vec, _dense_two_site_op(dims, i, ops_a[i], j, ops_b[j]) @ vec)
    assert np.allclose(c_full, ref_c, atol=1e-12)
    assert np.allclose(c_conn, ref_c - np.outer(ea, eb) / (norm_scale**2), atol=1e-12)

    pairs = [(0, 3), (1, 1), (3, 0), (2, 1)]
    c_pairs = correlator(psi, ops_a, ops_b, pairs=pairs, connected=True)
    assert np.allclose(c_pairs, [c_conn[i, j] for i, j in pairs], atol=1e-12)


@pytest.mark.unit
def test_entanglement_entropy_l1_and_rdm_oracle(rng: np.random.Generator) -> None:
    """Pattern B+E+D: von Neumann/Renyi entropies match exact RDM, L=1 returns empty, alpha validated."""
    s1 = [Site.spin(0.5)]
    psi1 = MPS.from_product(s1, [0])
    assert len(np.asarray(entanglement_entropy(psi1))) == 0
    with pytest.raises(ValueError, match="alpha must be finite"):
        entanglement_entropy(psi1, alpha=-1.0)
    with pytest.raises(ValueError, match="alpha must be finite"):
        entanglement_entropy(psi1, alpha=float("inf"))

    sites = [Site.spin(0.5) for _ in range(4)]
    bell = np.zeros((2, 2, 2, 2), dtype=np.float64)
    bell[0, 0, 0, 0] = 1.0 / np.sqrt(2.0)
    bell[0, 1, 1, 0] = 1.0 / np.sqrt(2.0)
    psi_bell = MPS.from_statevector(sites, bell.reshape(-1))
    assert np.allclose(entanglement_entropy(psi_bell), [0.0, np.log(2.0), 0.0], atol=1e-13)
    assert entanglement_entropy(psi_bell, bond=1, alpha=2.0) == pytest.approx(
        np.log(2.0), abs=1e-13
    )

    vec = rng.normal(size=16) + 1j * rng.normal(size=16)
    vec /= np.linalg.norm(vec)
    psi = MPS.from_statevector(sites, vec)
    sv2 = np.linalg.svd(vec.reshape(4, 4), compute_uv=False)
    ref_r2 = -np.log(np.sum(sv2**4))
    assert entanglement_entropy(psi, bond=1, alpha=2.0) == pytest.approx(ref_r2, abs=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_transition_elements_single_l1_and_collective_vs_dense(
    rng: np.random.Generator, use_complex: bool
) -> None:
    """Pattern E: single-site, L=1, and 1D/2D collective transition elements match dense <bra|O|ket>."""
    # L == 1 check
    s1 = [Site.spin(0.5)]
    psi_0 = MPS.from_product(s1, [0])
    psi_1 = MPS.from_product(s1, [1])
    assert transition_elements(psi_1, psi_0, "X", coeffs=[2.0]) == pytest.approx(2.0, abs=1e-13)

    sites = [Site.spin(0.5), Site.boson(3), Site.spin(0.5)]
    dims = (2, 3, 2)
    vb = rng.normal(size=12) + (1j * rng.normal(size=12) if use_complex else 0.0)
    vk = rng.normal(size=12) + (1j * rng.normal(size=12) if use_complex else 0.0)
    psi_b = MPS.from_statevector(sites, vb, normalize=False)
    psi_k = MPS.from_statevector(sites, vk, normalize=False)

    ops = [sites[0].op("Sp" if use_complex else "X"), sites[1].op("x"), sites[2].op("Z")]
    me = transition_elements(psi_b, psi_k, ops)
    ref = np.array([np.vdot(vb, _dense_single_site_op(dims, i, ops[i]) @ vk) for i in range(3)])
    assert np.allclose(me, ref, atol=1e-12)

    coeffs_1d = np.array([0.5, -1.2, 0.8])
    assert transition_elements(psi_b, psi_k, ops, coeffs=coeffs_1d) == pytest.approx(
        coeffs_1d @ ref, abs=1e-12
    )
    coeffs_2d = np.array([[0.5, -1.2, 0.8], [1.0, 0.0, -1.0]])
    assert np.allclose(
        transition_elements(psi_b, psi_k, ops, coeffs=coeffs_2d), coeffs_2d @ ref, atol=1e-12
    )


@pytest.mark.unit
def test_bare_overlaps_disambiguation_normalization_and_hungarian(rng: np.random.Generator) -> None:
    """Pattern B+D+E+F: K==L 2D ndarray configs, normalization consistency, IPR sampling, rectangular matching."""
    # Regression: K == L == 2 as 2D ndarray must return length-2 array, never a single scalar
    s2 = [Site.spin(0.5), Site.spin(0.5)]
    v2 = np.array([0.1, 0.3, 0.5, np.sqrt(1.0 - 0.35)]) * 2.5  # unnormalized (norm=2.5)!
    p2 = MPS.from_statevector(s2, v2, normalize=False)
    cfg_arr = np.array([[0, 1], [1, 0]])
    ovs_norm = bare_overlaps(p2, cfg_arr)
    ovs_raw = bare_overlaps(p2, cfg_arr, normalize=False)
    assert isinstance(ovs_norm, np.ndarray) and ovs_norm.shape == (2,)
    assert np.allclose(ovs_norm, [0.09, 0.25], atol=1e-13)
    assert np.allclose(ovs_raw, np.array([0.09, 0.25]) * (2.5**2), atol=1e-12)

    # Regression on L == 1: [0, 1] rejected, [[0], [1]] returns 2 overlaps, [0] returns 1 scalar
    s1 = [Site.spin(0.5)]
    p1 = MPS.from_product(s1, [np.array([0.6, 0.8])])
    assert bare_overlaps(p1, [0]) == pytest.approx(0.36, abs=1e-13)
    assert np.allclose(bare_overlaps(p1, [[0], [1]]), [0.36, 0.64], atol=1e-13)
    with pytest.raises(ValueError, match="Single configuration"):
        bare_overlaps(p1, [0, 1])

    # Guardrails: negative level, bad top_k, and bad n_samples are rejected
    with pytest.raises(IndexError):
        bare_overlaps(p2, [(-1, 0)])
    with pytest.raises(ValueError, match="top_k"):
        bare_overlaps(p2, top_k=0)
    with pytest.raises(ValueError, match="n_samples"):
        bare_overlaps(p2, n_samples=0)
    res_1samp = bare_overlaps(p2, n_samples=1, seed=0)
    assert isinstance(res_1samp, dict) and np.isnan(res_1samp["ipr_stderr"])

    # Basis rotation, exact IPR vs Ferris-Vidal unbiased sampling (no artificial 1e-3 floor)
    sites = [Site.boson(3) for _ in range(3)]
    vec = rng.normal(size=27) + 1j * rng.normal(size=27)
    vec /= np.linalg.norm(vec)
    psi_rand = MPS.from_statevector(sites, vec)
    q_rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    ov_rot = bare_overlaps(psi_rand, [1, 0, 2], basis_rotations=[q_rot, None, None])
    bare_vec = np.kron(np.kron(q_rot[:, 1], np.eye(3)[:, 0]), np.eye(3)[:, 2])
    assert ov_rot == pytest.approx(abs(np.vdot(bare_vec, vec)) ** 2, abs=1e-12)

    ipr_exact = bare_overlaps(psi_rand)
    ipr_samp = bare_overlaps(psi_rand, n_samples=6000, seed=42)
    assert isinstance(ipr_exact, dict) and isinstance(ipr_samp, dict)
    assert ipr_exact["ipr"] == pytest.approx(float(np.sum(np.abs(vec) ** 4)), abs=1e-13)
    assert abs(ipr_samp["ipr"] - ipr_exact["ipr"]) < 4.0 * ipr_samp["ipr_stderr"]
    # Exact sampled probability for top config matches exact statevector probability to machine precision
    top_cfg = ipr_samp["top_configs"][0]
    assert ipr_samp["top_overlaps"][0] == pytest.approx(bare_overlaps(psi_rand, top_cfg), abs=1e-13)

    # Rectangular match_bare_states (M=4 states vs K=2 configs -> unmatched reported, all_above_threshold=False)
    h = (
        MPOBuilder(s2)
        .add_local(0, "Z", 1.0)
        .add_local(1, "Z", 1.3)
        .add_bilinear(np.array([[0.0, 0.05], [0.0, 0.0]]), "X")
        .build()
    )
    spec = exact_diag(h, n_states=4)
    rect = match_bare_states(spec, np.array([[0, 1], [1, 0]]), min_overlap=0.5)
    assert len(rect["unmatched_state_indices"]) == 2
    assert rect["all_above_threshold"] is False
    with pytest.raises(ValueError, match="sequence of length-2"):
        match_bare_states(spec, [0, 1])  # type: ignore[arg-type]


@pytest.mark.unit
def test_effective_pauli_hamiltonian_fwht_roundtrip_and_zz_identity(
    rng: np.random.Generator,
) -> None:
    """Pattern A+B+C: FWHT reproduces exact energies, 2-qubit zeta_ZZ = 4*w_ZZ, and max_weight filter."""
    sites = [Site.boson(3), Site.boson(3)]
    h = (
        MPOBuilder(sites)
        .add_local(0, "n", 5.0)
        .add_local(0, "n2", -0.15)
        .add_local(1, "n", 5.45)
        .add_local(1, "n2", -0.15)
        .add_bilinear(np.array([[0.0, 0.03], [0.0, 0.0]]), "adag", "a", add_hc=True)
        .build()
    )
    cfgs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    spec = dmrg(h, targets=cfgs, max_bond_dim=12)
    assert isinstance(spec, SpectrumResult)
    matched = match_bare_states(spec, cfgs, min_overlap=0.9)
    assert matched["all_above_threshold"] is True
    e_map = {
        cfgs[int(c_idx)]: float(spec.energies[int(s_idx)])
        for s_idx, c_idx in zip(matched["state_indices"], matched["config_indices"], strict=True)
    }
    ed_spec = exact_diag(h, n_states=9)
    ed_matched = match_bare_states(ed_spec, cfgs, min_overlap=0.9)
    e_map_ed = {
        cfgs[int(c_idx)]: float(ed_spec.energies[int(s_idx)])
        for s_idx, c_idx in zip(
            ed_matched["state_indices"], ed_matched["config_indices"], strict=True
        )
    }
    for cfg in cfgs:
        assert e_map[cfg] == pytest.approx(e_map_ed[cfg], abs=1e-10)
    paulis = effective_pauli_hamiltonian(e_map)
    zeta_exact = e_map_ed[(1, 1)] - e_map_ed[(1, 0)] - e_map_ed[(0, 1)] + e_map_ed[(0, 0)]
    assert 4.0 * paulis["ZZ"] == pytest.approx(zeta_exact, abs=1e-10)

    e_rand = rng.normal(size=16)
    w_all = effective_pauli_hamiltonian(e_rand)
    for idx in range(16):
        bits = [(idx >> (3 - q)) & 1 for q in range(4)]
        reconstructed = sum(
            val * np.prod([(-1.0) ** bits[q] for q, ch in enumerate(label) if ch == "Z"])
            for label, val in w_all.items()
        )
        assert reconstructed == pytest.approx(e_rand[idx], abs=1e-13)

    w_le2 = effective_pauli_hamiltonian(e_rand, max_weight=2)
    assert len(w_le2) == 1 + 4 + 6
    assert all(k.count("Z") <= 2 for k in w_le2)

    with pytest.raises(ValueError, match="power of 2"):
        effective_pauli_hamiltonian([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="Expected all"):
        effective_pauli_hamiltonian({"00": 0.0, "01": 1.0})
