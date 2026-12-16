"""Unit tests for private tensor-algebra, Householder, environment, and Krylov kernels."""

from __future__ import annotations

import numpy as np
import pytest

from cirten._ops import (
    apply_eff_1site,
    apply_eff_2site,
    apply_mpo_to_statevector,
    build_householder_nullspace,
    diag_eff_2site,
    estimate_dmrg_memory_bytes,
    is_complex_dtype,
    krylov_solve,
    lq_right,
    mpo_norm_sq_expectation,
    promote_dtype,
    qr_left,
    renyi_entropy,
    step_left_env,
    step_right_env,
    svd_truncate,
)


@pytest.mark.unit
def test_dtype_helpers() -> None:
    """Pattern D: real vs complex dtype promotion and detection."""
    assert promote_dtype(np.ones(2), 3.0) == np.dtype(np.float64)
    assert promote_dtype(np.ones(2), 1j) == np.dtype(np.complex128)
    assert not is_complex_dtype(np.float64)
    assert is_complex_dtype(np.complex128)


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_qr_left_and_lq_right_identities(rng: np.random.Generator, use_complex: bool) -> None:
    """Pattern A+C: exact reconstruction and orthonormality with nonnegative R diagonal."""
    mat = rng.normal(size=(9, 5))
    if use_complex:
        mat = mat + 1j * rng.normal(size=(9, 5))
    q, r = qr_left(mat)
    assert np.allclose(q @ r, mat, atol=1e-13)
    assert np.allclose(q.conj().T @ q, np.eye(5), atol=1e-13)
    assert np.all(np.real(np.diag(r)) >= -1e-14)
    assert np.allclose(np.imag(np.diag(r)), 0.0, atol=1e-14)

    mat_wide = mat.conj().T
    l_mat, q_r = lq_right(mat_wide)
    assert np.allclose(l_mat @ q_r, mat_wide, atol=1e-13)
    assert np.allclose(q_r @ q_r.conj().T, np.eye(5), atol=1e-13)


@pytest.mark.unit
def test_svd_truncate_exact_error_svd_min_and_rank_zero(rng: np.random.Generator) -> None:
    """Pattern A+C+D: max_bond_dim, svd_min, normalize, and zero-singular-value trimming."""
    u0, _ = np.linalg.qr(rng.normal(size=(10, 6)))
    v0, _ = np.linalg.qr(rng.normal(size=(8, 6)))
    s_true = np.array([1.0, 0.5, 0.2, 1e-2, 1e-4, 0.0])
    mat = (u0 * s_true) @ v0.T

    # Default eps_floor drops the exact zero singular value.
    _, s_full, _, _ = svd_truncate(mat, normalize=False)
    assert len(s_full) == 5

    # max_bond_dim=3 truncation error matches exact sum of discarded squares.
    u, s, vh, err = svd_truncate(mat, max_bond_dim=3, normalize=False)
    assert len(s) == 3
    expected_err = float(np.sum(s_true[3:] ** 2))
    assert err == pytest.approx(expected_err, rel=1e-12)
    assert np.linalg.norm(mat - (u * s) @ vh) ** 2 == pytest.approx(expected_err, rel=1e-12)

    # svd_min + normalize=True branch
    _, s_rel, _, err_rel = svd_truncate(mat, svd_min=0.05, normalize=True)
    assert len(s_rel) == 3
    assert np.linalg.norm(s_rel) == pytest.approx(1.0, abs=1e-14)
    assert err_rel == pytest.approx(expected_err / float(np.sum(s_true**2)), rel=1e-12)

    # Zero matrix edge case
    u_z, s_z, vh_z, err_z = svd_truncate(np.zeros((4, 4)), max_bond_dim=2, normalize=True)
    assert s_z.shape == (1,) and err_z == 0.0 and u_z.shape == (4, 1) and vh_z.shape == (1, 4)


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_householder_nullspace_qr_orthogonality_and_edges(
    rng: np.random.Generator, use_complex: bool
) -> None:
    """Pattern C+D: V_L^H A_L = 0, V_L^H V_L = I, adjointness, zero-null, and complex-on-real guard."""
    bond_l, d, bond_k, bond_out = 4, 5, 6, 4
    raw = rng.normal(size=(bond_l * d, bond_k))
    if use_complex:
        raw = raw + 1j * rng.normal(size=(bond_l * d, bond_k))
    q_al, _ = qr_left(raw)
    al = q_al.reshape(bond_l, d, bond_k)

    hq = build_householder_nullspace(al, bond_out=bond_out)
    assert hq.null_dim == bond_l * d - bond_k
    assert hq.param_size == hq.null_dim * bond_out

    x = rng.normal(size=(hq.null_dim, bond_out))
    g = rng.normal(size=(bond_l, d, bond_out))
    if use_complex:
        x = x + 1j * rng.normal(size=(hq.null_dim, bond_out))
        g = g + 1j * rng.normal(size=(bond_l, d, bond_out))

    b = hq.apply_null(x)
    overlap_al = np.tensordot(np.conj(al), b, axes=([0, 1], [0, 1]))
    assert np.max(np.abs(overlap_al)) < 1e-13
    assert np.allclose(hq.apply_null_adj(b), x, atol=1e-13)
    assert np.vdot(b, g) == pytest.approx(np.vdot(x, hq.apply_null_adj(g)), rel=1e-13, abs=1e-13)

    if not use_complex:
        with pytest.raises(TypeError):
            hq.apply_null(x + 1j)
        with pytest.raises(TypeError):
            hq.apply_null_adj(g + 1j)

    # Edge case: null_dim == 0 (square full-rank site tensor)
    q_sq, _ = qr_left(rng.normal(size=(4, 4)))
    hq_zero = build_householder_nullspace(q_sq.reshape(2, 2, 4), bond_out=4)
    assert hq_zero.null_dim == 0
    assert hq_zero.apply_null(np.zeros((0, 4))).shape == (2, 2, 4)
    assert hq_zero.apply_null_adj(np.zeros((2, 2, 4))).shape == (0, 4)


@pytest.mark.unit
@pytest.mark.parametrize("use_complex", [False, True])
def test_env_steps_and_effective_hamiltonians_vs_dense(
    rng: np.random.Generator, use_complex: bool
) -> None:
    """Pattern E: step_left_env, step_right_env, apply_eff_1site/2site match explicit einsum."""

    def rarr(*shape: int) -> np.ndarray:
        a = rng.normal(size=shape)
        return a + 1j * rng.normal(size=shape) if use_complex else a

    env_l = rarr(3, 2, 4)
    bra = rarr(2, 3, 5)
    ket = rarr(4, 3, 6)
    w = rarr(3, 4, 3, 3)

    out_l = step_left_env(env_l, bra, w, ket)
    ref_l = np.einsum("abc,bde,afdg,cgk->fek", env_l, np.conj(bra), w, ket, optimize=True)
    assert np.allclose(out_l, ref_l, atol=1e-12)

    env_r = rarr(4, 5, 6)
    out_r = step_right_env(env_r, bra, w, ket)
    ref_r = np.einsum("fek,bde,afdg,cgk->abc", env_r, np.conj(bra), w, ket, optimize=True)
    assert np.allclose(out_r, ref_r, atol=1e-12)

    h_ket = apply_eff_1site(env_l, w, env_r, ket)
    assert np.vdot(bra, h_ket) == pytest.approx(np.einsum("abc,abc->", out_l, env_r), rel=1e-12)

    w2 = rarr(4, 2, 3, 3)
    env_r2 = rarr(2, 5, 6)
    theta = rarr(4, 3, 3, 6)
    h_th = apply_eff_2site(env_l, w, w2, env_r2, theta)
    ref_th = np.einsum("abc,cgjk,afdg,fhij,hlk->bdil", env_l, theta, w, w2, env_r2, optimize=True)
    assert np.allclose(h_th, ref_th, atol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("which", ["SA", "LA", "LM"])
@pytest.mark.parametrize("dense_threshold", [32, 4])
def test_krylov_solve_hermitian_which_consistency(which: str, dense_threshold: int) -> None:
    """Pattern B+F: dense and sparse Hermitian paths agree across SA, LA, and LM."""
    diag = np.array([-3.0, -0.5, 0.2, 1.0, 2.5, 4.0, 5.5, -6.0, 0.8, 3.2, -1.7, 2.1])
    h = np.diag(diag)
    evals, evecs = krylov_solve(
        lambda v: h @ v,
        len(diag),
        3,
        np.dtype(np.float64),
        hermitian=True,
        which=which,  # type: ignore[arg-type]
        dense_threshold=dense_threshold,
        v0=np.ones(len(diag)),
    )
    if which == "SA":
        expected = np.sort(diag)[:3]
    elif which == "LA":
        expected = np.sort(diag)[::-1][:3]
    else:
        expected = diag[np.argsort(-np.abs(diag))[:3]]
    assert np.allclose(evals, expected, atol=1e-11)
    for k in range(3):
        assert np.linalg.norm(h @ evecs[:, k] - evals[k] * evecs[:, k]) < 1e-10


@pytest.mark.unit
def test_krylov_solve_non_hermitian(rng: np.random.Generator) -> None:
    """Pattern E: non-Hermitian Arnoldi hook matches dense numpy.linalg.eig."""
    nh = rng.normal(size=(14, 14)) + 1j * rng.normal(size=(14, 14))
    ev_ref = np.linalg.eigvals(nh)
    ev_ref = ev_ref[np.argsort(np.real(ev_ref))]
    evals_nh, evecs_nh = krylov_solve(
        lambda v: nh @ v,
        14,
        2,
        np.dtype(np.complex128),
        hermitian=False,
        which="SR",
        dense_threshold=6,
    )
    assert np.allclose(evals_nh, ev_ref[:2], atol=1e-10)
    for k in range(2):
        assert np.linalg.norm(nh @ evecs_nh[:, k] - evals_nh[k] * evecs_nh[:, k]) < 1e-9


@pytest.mark.unit
def test_entropy_memory_and_multibond_mpo_apply(rng: np.random.Generator) -> None:
    """Pattern B+D+E: closed-form entropies, RAM estimator, and bond-dim > 1 MPO apply & H^H H."""
    assert renyi_entropy(np.array([1.0])) == pytest.approx(0.0, abs=1e-14)
    assert renyi_entropy(np.array([0.0])) == pytest.approx(0.0, abs=1e-14)
    bell = np.array([1.0, 1.0]) / np.sqrt(2.0)
    assert renyi_entropy(bell, alpha=1.0) == pytest.approx(np.log(2.0), rel=1e-13)
    assert renyi_entropy(bell, alpha=2.0) == pytest.approx(np.log(2.0), rel=1e-13)
    with pytest.raises(ValueError):
        renyi_entropy(bell, alpha=0.0)

    mem_real = estimate_dmrg_memory_bytes(20, 10, 8, 64, complex_dtype=False)
    mem_cplx = estimate_dmrg_memory_bytes(20, 10, 8, 64, complex_dtype=True)
    assert mem_cplx == 2 * mem_real and mem_real > 0

    # Bond-dim-2 MPO vs dense Kronecker oracle
    w0 = rng.normal(size=(1, 2, 2, 2)) + 1j * rng.normal(size=(1, 2, 2, 2))
    w1 = rng.normal(size=(2, 2, 3, 3))
    w2 = rng.normal(size=(2, 1, 2, 2))
    h_dense = np.zeros((12, 12), dtype=np.complex128)
    for a in range(2):
        for b in range(2):
            h_dense += np.kron(np.kron(w0[0, a], w1[a, b]), w2[b, 0])
    vec = rng.normal(size=12) + 1j * rng.normal(size=12)
    got = apply_mpo_to_statevector([w0, w1, w2], vec, (2, 3, 2))
    assert np.allclose(got, h_dense @ vec, atol=1e-12)

    # Also verify mpo_norm_sq_expectation against ||H v||^2 on a product MPS
    a0 = rng.normal(size=(1, 2, 1))
    a1 = rng.normal(size=(1, 3, 1))
    a2 = rng.normal(size=(1, 2, 1))
    v_prod = np.kron(np.kron(a0.ravel(), a1.ravel()), a2.ravel())
    norm_sq_got = mpo_norm_sq_expectation([w0, w1, w2], [a0, a1, a2])
    assert norm_sq_got == pytest.approx(float(np.linalg.norm(h_dense @ v_prod) ** 2), rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("cplx", [False, True])
def test_diag_eff_2site_matches_explicit_columns(rng: np.random.Generator, cplx: bool) -> None:
    """Pattern E: diag_eff_2site matches exact diagonal of apply_eff_2site for real and complex."""
    vl, d1, d2, vr, dw = 3, 2, 3, 2, 3
    el = rng.normal(size=(dw, vl, vl)) + (1j * rng.normal(size=(dw, vl, vl)) if cplx else 0.0)
    el = 0.5 * (el + np.conj(np.swapaxes(el, 1, 2)))
    er = rng.normal(size=(dw, vr, vr)) + (1j * rng.normal(size=(dw, vr, vr)) if cplx else 0.0)
    er = 0.5 * (er + np.conj(np.swapaxes(er, 1, 2)))
    w1 = rng.normal(size=(dw, dw, d1, d1)) + (
        1j * rng.normal(size=(dw, dw, d1, d1)) if cplx else 0.0
    )
    w1 = 0.5 * (w1 + np.conj(np.swapaxes(w1, 2, 3)))
    w2 = rng.normal(size=(dw, dw, d2, d2)) + (
        1j * rng.normal(size=(dw, dw, d2, d2)) if cplx else 0.0
    )
    w2 = 0.5 * (w2 + np.conj(np.swapaxes(w2, 2, 3)))
    got = diag_eff_2site(el, w1, w2, er).reshape(-1)
    dim = vl * d1 * d2 * vr
    ref = np.empty(dim, dtype=np.float64)
    for k in range(dim):
        e_k = np.zeros(dim, dtype=el.dtype)
        e_k[k] = 1.0
        ref[k] = float(
            np.real(apply_eff_2site(el, w1, w2, er, e_k.reshape(vl, d1, d2, vr)).ravel()[k])
        )
    assert np.allclose(got, ref, atol=1e-13)
