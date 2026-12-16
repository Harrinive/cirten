"""Unit tests for ``cirten.mpo`` (MPO, MPOBuilder, SVD bilinears, strings, cells, compression)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

from cirten._mpo_build import factorize_upper_bilinear, reconstruct_upper_bilinear
from cirten.mpo import MPO, MPOBuilder
from cirten.mps import MPS
from cirten.site import Site


def _kron_list(mats: list[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_bilinear_factorization_roundtrip_and_roundoff_floor(
    rng: np.random.Generator, use_complex: bool
) -> None:
    """Pattern A+D: exact upper-triangular reconstruction and abs_tol roundoff suppression."""
    n = 12
    u = rng.normal(size=(n, 2))
    v = rng.normal(size=(n, 2))
    if use_complex:
        u = u + 1j * rng.normal(size=(n, 2))
        v = v + 1j * rng.normal(size=(n, 2))
    mat = u @ v.T + 1e-15 * rng.normal(size=(n, n))
    fac = factorize_upper_bilinear(mat, rtol=1e-13, abs_tol=1e-14)
    assert fac.max_rank <= 2
    recon = reconstruct_upper_bilinear(fac)
    assert np.allclose(np.triu(recon, k=1), np.triu(mat, k=1), atol=1e-13)

    noise = 1e-15 * rng.normal(size=(n, n))
    fac_zero = factorize_upper_bilinear(noise, rtol=1e-13, abs_tol=1e-14)
    assert fac_zero.max_rank == 0


@pytest.mark.unit
def test_mpo_builder_full_vs_upper_bilinear_and_heterogeneous_sites(
    rng: np.random.Generator,
) -> None:
    """Pattern E: add_bilinear honors full matrices (both triangles), add_hc, include_diagonal, and sparse heterogeneous sites."""
    sites = [Site.spin(0.5), Site.boson(2), Site.spin(0.5)]
    # Coupling only between spin sites 0 and 2 (site 1 is boson without 'Z').
    j_sym = np.array([[0.0, 0.0, 0.7], [0.0, 0.0, 0.0], [0.7, 0.0, 0.0]])
    m_full = MPOBuilder(sites).add_bilinear(j_sym, "Z", coeff=0.5, label="zz").build()
    m_upper = MPOBuilder(sites).add_bilinear(np.triu(j_sym, 1), "Z", coeff=1.0, label="zz").build()
    ref = 0.7 * _kron_list([sites[0].op("Z"), np.eye(2), sites[2].op("Z")])
    assert np.allclose(m_full.to_dense_matrix(), ref, atol=1e-13)
    assert np.allclose(m_upper.to_dense_matrix(), ref, atol=1e-13)
    assert m_full.channel_ranks["zz"] == 1

    # Duplicate labels deduplicate cleanly rather than clobbering channel_ranks.
    m_dup = (
        MPOBuilder(sites)
        .add_bilinear(np.triu(j_sym, 1), "Z", label="zz")
        .add_bilinear(np.triu(j_sym, 1), "X", label="zz")
        .build()
    )
    assert set(m_dup.channel_ranks.keys()) == {"zz", "zz_2"}

    # Asymmetric A != B hopping with add_hc=True and include_diagonal=True
    b_sites = [Site.boson(2), Site.boson(2), Site.boson(2)]
    t_mat = np.array([[0.3, 0.5 + 0.2j, 0.0], [0.0, 0.0, -0.4j], [0.0, 0.0, 0.1]])
    m_hop = (
        MPOBuilder(b_sites)
        .add_bilinear(t_mat, "adag", "a", include_diagonal=True, add_hc=True)
        .build()
    )
    assert m_hop.is_hermitian()
    eyes = [np.eye(2, dtype=np.complex128) for _ in range(3)]
    h_ref = np.zeros((8, 8), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            if t_mat[i, j] == 0:
                continue
            if i == j:
                mats = list(eyes)
                mats[i] = b_sites[i].op("adag") @ b_sites[i].op("a")
                term = t_mat[i, i] * _kron_list(mats)
            else:
                mats = list(eyes)
                mats[i] = b_sites[i].op("adag")
                mats[j] = b_sites[j].op("a")
                term = t_mat[i, j] * _kron_list(mats)
            h_ref += term + term.conj().T
    assert np.allclose(m_hop.to_dense_matrix(), h_ref, atol=1e-13)


@pytest.mark.unit
def test_mpo_builder_dense_oracle_bilinear_strings_cells_and_compress(
    rng: np.random.Generator,
) -> None:
    """Pattern E: MPO combining local_energies + bilinear + cosine string + cell MPO matches kron."""
    sites = [Site.boson(2, name=f"b{i}") for i in range(4)]
    sites = [
        Site(2, operators={k: s.op(k) for k in s.operator_names}, evals=np.array([0.5, 1.8]))
        for s in sites
    ]
    k_mat = np.triu(rng.normal(size=(4, 4)), k=1)
    f0 = expm(0.3j * sites[0].op("x"))
    f2 = expm(-0.4j * sites[2].op("x"))
    f3 = expm(0.2j * sites[3].op("x"))
    c_str = -0.7 * np.exp(0.5j)
    op_a = sites[1].op("x") @ sites[1].op("x")
    op_b = sites[2].op("n")
    cell_tensors = [op_a.reshape(1, 1, 2, 2), op_b.reshape(1, 1, 2, 2)]

    builder = MPOBuilder(sites).add_local_energies(shift_ground=True)
    builder.add_bilinear(k_mat, "x", "x", label="ind")
    builder.add_string([(0, f0), (2, f2), (3, f3)], coeff=c_str, add_hc=True)
    builder.add_string([(1, "x"), (1, "x")], coeff=0.25)  # repeated site index -> x^2
    builder.add_string([], coeff=0.3)  # empty string -> scalar offset
    builder.add_cell_mpo(1, cell_tensors)
    builder.add_cell_mpo(0, [sites[0].op("n").reshape(1, 1, 2, 2)])  # m_len == 1 cell
    mpo = builder.build(compress=False)
    mpo_comp = mpo.compress()

    assert mpo.energy_offset == pytest.approx(4 * 0.5 + 0.3, abs=1e-14)
    eyes = [np.eye(2, dtype=np.complex128) for _ in range(4)]
    h_ref = np.zeros((16, 16), dtype=np.complex128)
    for i in range(4):
        mats = list(eyes)
        mats[i] = np.diag([0.0, 1.3])
        h_ref += _kron_list(mats)
    for i in range(4):
        for j in range(i + 1, 4):
            mats = list(eyes)
            mats[i] = sites[i].op("x")
            mats[j] = sites[j].op("x")
            h_ref += k_mat[i, j] * _kron_list(mats)
    str_mat = _kron_list([f0, eyes[1], f2, f3])
    h_ref += c_str * str_mat + np.conj(c_str) * str_mat.conj().T
    h_ref += 0.25 * _kron_list([eyes[0], op_a, eyes[2], eyes[3]])
    h_ref += _kron_list([eyes[0], op_a, op_b, eyes[3]])
    h_ref += _kron_list([sites[0].op("n"), eyes[1], eyes[2], eyes[3]])

    assert mpo.is_hermitian()
    assert np.allclose(mpo.to_dense_matrix(include_offset=False), h_ref, atol=1e-13)
    assert np.allclose(mpo_comp.to_dense_matrix(include_offset=False), h_ref, atol=1e-12)
    assert mpo_comp.max_bond_dim <= mpo.max_bond_dim


@pytest.mark.unit
def test_mpo_large_system_is_hermitian_no_int64_overflow() -> None:
    """Pattern D: L=40 d=10 MPO takes probed is_hermitian without int64 overflow."""
    sites = [Site.boson(10) for _ in range(40)]
    b = MPOBuilder(sites)
    j = np.diag(np.ones(39), k=1)
    b.add_bilinear(j, "x", "x", coeff=0.1)
    for i in range(40):
        b.add_local(i, "n", coeff=1.0)
    h = b.build()
    assert h.is_hermitian()

    # Non-Hermitian large MPO (even tiny 1e-8 perturbation on 1 of 40 sites) is caught.
    b_nh = MPOBuilder(sites).add_local(10, "a", coeff=2.0)
    assert not b_nh.build().is_hermitian()
    b_tiny_nh = MPOBuilder(sites).add_local(0, "n", coeff=1.0).add_local(25, "a", coeff=1e-8)
    assert not b_tiny_nh.build().is_hermitian(tol=1e-10)


@pytest.mark.unit
def test_mpo_non_hermitian_unnormalized_hdf5_and_validation(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    """Pattern A+C+D+E: dagger, unnormalized variance/expectation, include_offset, HDF5, and error guards."""
    sites = [Site.spin(0.5) for _ in range(3)]
    mpo = (
        MPOBuilder(sites)
        .add_local(0, "Sp", coeff=0.5 + 0.3j)
        .add_string([(0, "X"), (1, "Y"), (2, "Sp")], coeff=0.7j)
        .build(energy_offset=2.5)
    )
    assert not mpo.is_hermitian()
    h_mat = mpo.to_dense_matrix(include_offset=False)
    assert np.allclose(mpo.dagger().to_dense_matrix(), h_mat.conj().T, atol=1e-13)

    # Unnormalized state (norm = 2.5): expectation scales with norm^2, variance is scale-invariant.
    v1 = rng.normal(size=8) + 1j * rng.normal(size=8)
    v1_unit = v1 / np.linalg.norm(v1)
    p_unit = MPS.from_statevector(sites, v1_unit, normalize=True)
    p_scaled = MPS.from_statevector(sites, 2.5 * v1_unit, normalize=False)
    assert mpo.expectation(p_scaled, include_offset=True) == pytest.approx(
        6.25 * mpo.expectation(p_unit, include_offset=True), rel=1e-12
    )
    assert mpo.variance(p_scaled) == pytest.approx(mpo.variance(p_unit), rel=1e-12)
    applied = mpo.apply(p_unit, include_offset=True, normalize=False)
    assert np.allclose(applied.to_statevector(), (h_mat + 2.5 * np.eye(8)) @ v1_unit, atol=1e-12)

    # HDF5 preserves channel_ranks and energy_offset; MPS.load rejects MPO file.
    mpo_bilin = (
        MPOBuilder(sites)
        .add_bilinear(np.diag([1.0, 1.0], 1), "Z", label="zz")
        .build(energy_offset=1.5)
    )
    out_path = tmp_path / "op.h5"
    mpo_bilin.save(out_path)
    loaded = MPO.load(out_path)
    assert loaded.energy_offset == pytest.approx(1.5)
    assert loaded.channel_ranks == {"zz": 1}
    assert np.allclose(loaded.to_dense_matrix(), mpo_bilin.to_dense_matrix(), atol=1e-14)

    # Error guards: mismatched internal cell bond & imaginary constant in empty string
    with pytest.raises(ValueError, match="bond mismatch"):
        MPOBuilder(sites).add_cell_mpo(0, [np.zeros((1, 2, 2, 2)), np.zeros((3, 1, 2, 2))])
    with pytest.raises(ValueError, match="non-real"):
        MPOBuilder(sites).add_string([], coeff=1j)
