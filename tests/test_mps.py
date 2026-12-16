"""Unit tests for ``cirten.mps.MPS`` canonical form, Schmidt spectra, compression, and HDF5."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from cirten.mpo import MPOBuilder
from cirten.mps import MPS
from cirten.site import Site


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_mps_statevector_roundtrip_canonical_and_schmidt_oracle(
    rng: np.random.Generator, use_complex: bool
) -> None:
    """Pattern A+C+E: statevector round-trip, A_L/A_R/A_C gauge, and Schmidt spectra vs np.linalg.svd."""
    sites = [Site.spin(0.5), Site.boson(3), Site.spin(0.5), Site.boson(2)]
    dims = tuple(s.dim for s in sites)
    total = int(np.prod(dims))
    vec = rng.normal(size=total)
    if use_complex:
        vec = vec + 1j * rng.normal(size=total)
    vec = vec / np.linalg.norm(vec)

    psi = MPS.from_statevector(sites, vec, normalize=True)
    assert np.allclose(psi.to_statevector(), vec, atol=1e-13)
    assert psi.norm == pytest.approx(1.0, abs=1e-14)
    assert psi.overlap(psi) == pytest.approx(1.0, abs=1e-13)

    # Verify cached Schmidt singular values at every cut against independent np.linalg.svd.
    for b in range(psi.L - 1):
        left_dim = int(np.prod(dims[: b + 1]))
        s_ref = np.linalg.svd(vec.reshape(left_dim, -1), compute_uv=False)
        s_ref = s_ref[s_ref > 1e-14]
        s_got = psi.singular_values(b)
        assert np.allclose(s_got, s_ref, atol=1e-12)
    assert len(psi.all_singular_values()) == psi.L - 1

    al, ar, ac, s_list = psi.canonical_forms()
    for i in range(psi.L):
        vl, d, vr = al[i].shape
        m_l = al[i].reshape(vl * d, vr)
        assert np.allclose(m_l.conj().T @ m_l, np.eye(vr), atol=1e-13)
        vl_r, d_r, vr_r = ar[i].shape
        m_r = ar[i].reshape(vl_r, d_r * vr_r)
        assert np.allclose(m_r @ m_r.conj().T, np.eye(vl_r), atol=1e-13)
        chain = [*al[:i], ac[i], *ar[i + 1 :]]
        rebuilt = MPS(sites, chain, normalize=False)
        assert np.allclose(rebuilt.to_statevector(), vec, atol=1e-13)
    assert len(s_list) == psi.L + 1


@pytest.mark.unit
def test_mps_compress_scale_invariance_and_fresh_schmidt_spectra(rng: np.random.Generator) -> None:
    """Pattern C+E: relative truncation error is norm-invariant and Schmidt spectra refresh after compress."""
    sites = [Site.spin(0.5) for _ in range(6)]
    vec = rng.normal(size=64)
    vec /= np.linalg.norm(vec)

    p_unit = MPS.from_statevector(sites, vec, normalize=True)
    p_scaled = MPS.from_statevector(sites, 6.5 * vec, normalize=False)
    err_unit = p_unit.compress(max_bond_dim=2, normalize=True)
    err_scaled = p_scaled.compress(max_bond_dim=2, normalize=False)
    assert err_scaled == pytest.approx(err_unit, rel=1e-12)
    assert p_unit.max_bond_dim <= 2

    # Cached Schmidt values must match exact SVD of the compressed statevector (not stale pre-trunc).
    comp_vec = p_unit.to_statevector()
    for b in range(p_unit.L - 1):
        s_ref = np.linalg.svd(comp_vec.reshape(2 ** (b + 1), -1), compute_uv=False)
        s_ref = s_ref[s_ref > 1e-13]
        assert np.allclose(p_unit.singular_values(b), s_ref, atol=1e-12)


@pytest.mark.unit
def test_mps_unnormalized_move_center_add_and_single_site(rng: np.random.Generator) -> None:
    """Pattern A+C+E: normalize=False, move_center, MPS.add, product bond dim 1, and L=1 edge cases."""
    sites = [Site.spin(0.5) for _ in range(4)]
    vec = 3.5 * (rng.normal(size=16) + 1j * rng.normal(size=16))
    vec = vec / np.linalg.norm(vec) * 3.5
    psi = MPS.from_statevector(sites, vec, normalize=False)
    assert psi.norm == pytest.approx(3.5, rel=1e-13)
    for target in (0, 2, 3, 1):
        psi.move_center(target)
        assert psi.center == target
        assert np.allclose(psi.to_statevector(), vec, atol=1e-13)

    # Product state encoded via from_statevector collapses zero singular values to bond_dims = (1, 1, 1).
    v_prod = np.zeros(16)
    v_prod[5] = 1.0
    p_prod = MPS.from_statevector(sites, v_prod)
    assert p_prod.bond_dims == (1, 1, 1)

    # Linear combination and copy independence
    p1 = MPS.from_product(sites, [0, 1, 0, 1])
    p2 = MPS.from_product(sites, [np.array([1.0, 1.0j]) / np.sqrt(2.0), 0, 1, 0])
    combo = p1.add(p2, alpha=0.6, beta=-0.8j, normalize=False)
    assert np.allclose(
        combo.to_statevector(), 0.6 * p1.to_statevector() - 0.8j * p2.to_statevector(), atol=1e-13
    )
    clone = p1.copy()
    clone.move_center(3)
    assert p1.center == 0

    # L == 1 edge cases
    s1 = [Site.spin(0.5)]
    q1 = MPS.from_product(s1, [np.array([0.6, 0.8])])
    q2 = MPS.from_product(s1, [np.array([0.8, -0.6])])
    assert q1.compress(max_bond_dim=1) == 0.0
    assert q1.move_center(0).center == 0
    assert len(q1.canonical_forms()[0]) == 1
    assert np.allclose(q1.add(q2, alpha=1.0, beta=1.0).to_statevector(), [1.4, 0.2], atol=1e-13)


@pytest.mark.unit
def test_mps_error_guards_zero_cancel_and_lossy_cast() -> None:
    """Pattern D: zero state, cancelling add, and lossy complex->float64 casts raise ValueError."""
    sites = [Site.spin(0.5) for _ in range(3)]
    with pytest.raises(ValueError):
        MPS.from_statevector(sites, np.zeros(8), normalize=True)
    with pytest.raises(ValueError):
        MPS.from_product(sites, [np.zeros(2), 0, 0], normalize=True)

    p = MPS.from_product(sites, [0, 1, 0])
    with pytest.raises(ValueError):
        p.add(p, alpha=1.0, beta=-1.0, normalize=True)

    p_cplx = MPS.from_product(sites, [np.array([1.0, 1j]) / np.sqrt(2.0), 0, 0])
    with pytest.raises(ValueError):
        p_cplx.astype(np.float64)
    with pytest.raises(ValueError):
        MPS.from_product(sites, [np.array([1.0, 1j]), 0, 0], dtype=np.float64)

    # Lossless complex128 -> float64 succeeds when imaginary part is zero.
    p_real_as_c = p.astype(np.complex128)
    assert p_real_as_c.dtype == np.dtype(np.complex128)
    p_back = p_real_as_c.astype(np.float64)
    assert p_back.dtype == np.dtype(np.float64)


@pytest.mark.unit
def test_mps_hdf5_roundtrip_operators_and_kind_guard(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    """Pattern A+D: HDF5 preserves operators, Schmidt spectra, metadata, and rejects MPO files."""
    sites = [
        Site.boson(3, name="b0"),
        Site(
            4,
            operators={"custom": np.diag([1.0, 2.0, 3.0, 4.0])},
            name="vec",
            leg_dims=(2, 2),
            charges={"parity": np.array([0, 1, 0, 1])},
        ),
        Site.spin(0.5, name="q2"),
    ]
    vec = rng.normal(size=24) + 1j * rng.normal(size=24)
    psi = MPS.from_statevector(sites, vec, normalize=False)
    path = tmp_path / "state.h5"
    psi.save(path)

    with h5py.File(path, "r") as f:
        assert int(f.attrs["schema_version"]) == 1
        assert str(f.attrs["kind"]) == "mps"
        assert str(f.attrs["representation"]) == "dense"

    loaded = MPS.load(path)
    assert loaded.dims == psi.dims
    assert loaded.norm == pytest.approx(psi.norm, rel=1e-14)
    assert loaded.sites[2].has_op("Z") and loaded.sites[0].has_op("a")
    assert np.allclose(loaded.sites[1].op("custom"), np.diag([1.0, 2.0, 3.0, 4.0]))
    assert np.allclose(loaded.singular_values(0), psi.singular_values(0), atol=1e-14)
    assert np.allclose(loaded.to_statevector(), psi.to_statevector(), atol=1e-14)

    # Loading an MPO checkpoint via MPS.load must raise ValueError (not bare KeyError).
    mpo_path = tmp_path / "op.h5"
    MPOBuilder(sites).add_local(2, "Z").build().save(mpo_path)
    with pytest.raises(ValueError, match="kind"):
        MPS.load(mpo_path)
