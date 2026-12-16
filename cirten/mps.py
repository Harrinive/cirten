r"""Backend-agnostic canonical finite Matrix Product State (MPS) representation."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from pathlib import Path

import numpy as np

from ._io import load_mps_h5, save_mps_h5
from ._ops import (
    canonical_sweep_left_to_right,
    canonical_sweep_right_to_left,
    compute_canonical_forms,
    is_complex_dtype,
    promote_dtype,
    shift_left_step,
    shift_right_step,
    svd_truncate,
)
from .site import Site

__all__ = ["MPS"]

_ZERO_NORM_TOL = 1e-15


def _validate_site_tensors(
    sites: tuple[Site, ...], tensors: list[np.ndarray]
) -> tuple[list[np.ndarray], np.dtype]:
    """Validate shapes ``(vL, p, vR)`` and promote tensors to float64/complex128."""
    n_sites = len(sites)
    if n_sites == 0:
        raise ValueError("MPS requires at least one site")
    if len(tensors) != n_sites:
        raise ValueError(f"Expected {n_sites} tensors, got {len(tensors)}")
    dtype = promote_dtype(*tensors)
    checked: list[np.ndarray] = []
    prev_vr = 1
    for i, (site, arr_raw) in enumerate(zip(sites, tensors, strict=True)):
        arr = np.asarray(arr_raw, dtype=dtype)
        if arr.ndim != 3:
            raise ValueError(f"Site {i} tensor must be 3D (vL, p, vR), got shape {arr.shape}")
        if arr.shape[0] != prev_vr:
            raise ValueError(
                f"Bond mismatch at site {i}: expected vL={prev_vr}, got {arr.shape[0]}"
            )
        if arr.shape[1] != site.dim:
            raise ValueError(
                f"Physical dim mismatch at site {i}: expected {site.dim}, got {arr.shape[1]}"
            )
        prev_vr = arr.shape[2]
        checked.append(arr.copy())
    if prev_vr != 1:
        raise ValueError(f"Right boundary bond must have dim 1 for open MPS, got {prev_vr}")
    return checked, dtype


def _statevector_to_mps_with_err(
    sites: Sequence[Site],
    statevector: np.ndarray,
    *,
    max_bond_dim: int | None = None,
    svd_min: float = 0.0,
    normalize: bool = True,
) -> tuple[MPS, float]:
    """Decompose a dense statevector into a canonical MPS and return ``(mps, rel_trunc_err)``."""
    dims = tuple(s.dim for s in sites)
    vec = np.asarray(statevector)
    total = prod(dims)
    if vec.size != total:
        raise ValueError(f"Statevector size {vec.size} does not match prod(dims)={total}")
    init_norm_sq = float(np.real(np.vdot(vec, vec)))
    if normalize and init_norm_sq <= _ZERO_NORM_TOL**2:
        raise ValueError("Cannot normalize a zero-norm statevector")
    dtype = promote_dtype(vec)
    rem = vec.astype(dtype).reshape(1, -1)
    tensors: list[np.ndarray] = []
    bond_l = 1
    trunc_abs = 0.0
    for d in dims[:-1]:
        mat = rem.reshape(bond_l * d, -1)
        u, s, vh, err = svd_truncate(
            mat, max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=False
        )
        trunc_abs += err
        bond_r = len(s)
        tensors.append(u.reshape(bond_l, d, bond_r))
        rem = s[:, None] * vh
        bond_l = bond_r
    tensors.append(rem.reshape(bond_l, dims[-1], 1))
    mps = MPS(sites, tensors, center=len(sites) - 1, normalize=normalize)
    rel_err = trunc_abs / init_norm_sq if init_norm_sq > 0.0 else 0.0
    return mps, float(rel_err)


class MPS:
    r"""Finite open-boundary Matrix Product State in mixed-canonical form.

    Site tensors follow the universal index order ``(vL, p, vR)``. Raw storage is
    encapsulated behind accessor methods so future block-sparse or GPU representations
    remain API-compatible. Every constructed ``MPS`` is canonical with exact cached bond
    Schmidt spectra. When ``normalize=False``, the state norm is retained on the
    orthogonality-center tensor while Schmidt spectra remain unit-normalized.

    Parameters
    ----------
    sites : Sequence[Site]
        Local Hilbert spaces along the 1D chain.
    tensors : Sequence[np.ndarray]
        Site tensors of shape ``(vL, p, vR)``.
    center : int, optional
        Target orthogonality center site ``0 <= center < len(sites)``.
    normalize : bool, optional
        If ``True`` (default), normalize the MPS to unit 2-norm (raises ``ValueError``
        for zero-norm states).
    """

    def __init__(
        self,
        sites: Sequence[Site],
        tensors: Sequence[np.ndarray],
        *,
        center: int = 0,
        normalize: bool = True,
    ) -> None:
        self._sites = tuple(s.copy() for s in sites)
        n_sites = len(self._sites)
        if not (0 <= center < n_sites):
            raise ValueError(f"center must satisfy 0 <= center < {n_sites}, got {center}")
        checked, dtype = _validate_site_tensors(self._sites, list(tensors))
        self._tensors: list[np.ndarray] = checked
        self._dtype: np.dtype = dtype
        self._center: int = center
        self._singular_values: list[np.ndarray] = [
            np.array([1.0], dtype=np.float64) for _ in range(n_sites + 1)
        ]
        self._norm: float = 1.0
        self.canonicalize(center=center, normalize=normalize)

    @classmethod
    def _from_trusted_canonical(
        cls,
        sites: tuple[Site, ...],
        tensors: list[np.ndarray],
        singular_values: list[np.ndarray],
        center: int,
        norm: float,
    ) -> MPS:
        """Internal fast path for pre-validated canonical data (copy / HDF5 load)."""
        checked, dtype = _validate_site_tensors(sites, tensors)
        obj = cls.__new__(cls)
        obj._sites = tuple(s.copy() for s in sites)
        obj._tensors = checked
        obj._dtype = dtype
        obj._center = center
        obj._singular_values = [sv.copy() for sv in singular_values]
        obj._norm = float(norm)
        return obj

    @property
    def L(self) -> int:
        """Number of sites in the MPS chain."""
        return len(self._sites)

    @property
    def sites(self) -> tuple[Site, ...]:
        """Tuple of local :class:`Site` descriptors."""
        return self._sites

    @property
    def dims(self) -> tuple[int, ...]:
        """Tuple of local physical dimensions ``(d_0, ..., d_{L-1})``."""
        return tuple(s.dim for s in self._sites)

    @property
    def bond_dims(self) -> tuple[int, ...]:
        """Internal virtual bond dimensions across bonds ``0 .. L-2``."""
        return tuple(int(self._tensors[i].shape[2]) for i in range(self.L - 1))

    @property
    def max_bond_dim(self) -> int:
        """Maximum internal bond dimension."""
        return max(self.bond_dims, default=1)

    @property
    def dtype(self) -> np.dtype:
        """Scalar data type (``float64`` or ``complex128``)."""
        return self._dtype

    @property
    def center(self) -> int:
        """Current orthogonality center site index."""
        return self._center

    @property
    def norm(self) -> float:
        """Euclidean 2-norm :math:`\\lVert \\psi \\rVert_2` of the state."""
        return self._norm

    def site_tensor(self, site: int) -> np.ndarray:
        """Return a copy of the site tensor ``(vL, p, vR)`` at ``site``."""
        return self._tensors[site].copy()

    def to_dense_tensors(self) -> list[np.ndarray]:
        """Return copies of all site tensors ``[(vL, p, vR), ...]``."""
        return [t.copy() for t in self._tensors]

    def singular_values(self, bond: int) -> np.ndarray:
        r"""Return unit-normalized Schmidt singular values on internal ``bond`` (``0 <= bond < L - 1``)."""
        if not (0 <= bond < self.L - 1):
            raise IndexError(f"bond must satisfy 0 <= bond < {self.L - 1}, got {bond}")
        return self._singular_values[bond + 1].copy()

    def all_singular_values(self) -> list[np.ndarray]:
        """Return unit-normalized Schmidt singular values for every internal bond ``0 .. L - 2``."""
        return [self._singular_values[b + 1].copy() for b in range(self.L - 1)]

    def canonical_forms(
        self,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        r"""Return unit-normalized ``(A_L, A_R, A_C, singular_values)`` canonical tensors.

        Satisfies :math:`A_L[i]^\dagger A_L[i] = I`, :math:`A_R[i] A_R[i]^\dagger = I`,
        and :math:`A_L[0]\cdots A_L[i-1] A_C[i] A_R[i+1]\cdots A_R[L-1] = \lvert\psi\rangle/\lVert\psi\rVert`.
        """
        return compute_canonical_forms(self._tensors)

    def canonicalize(self, *, center: int = 0, normalize: bool = True) -> MPS:
        """Bring the MPS into mixed-canonical form at ``center`` and refresh Schmidt spectra."""
        if not (0 <= center < self.L):
            raise ValueError(f"center must satisfy 0 <= center < {self.L}, got {center}")
        work = canonical_sweep_right_to_left(self._tensors, center)
        work = canonical_sweep_left_to_right(work, center)
        norm_val = float(np.linalg.norm(work[center]))
        if normalize:
            if norm_val <= _ZERO_NORM_TOL:
                raise ValueError(
                    f"Cannot normalize MPS with near-zero norm ({norm_val:.3e} <= {_ZERO_NORM_TOL})"
                )
            work[center] = work[center] / norm_val
            self._norm = 1.0
        else:
            self._norm = norm_val
        self._tensors = work
        self._center = center
        _, _, _, s_list = compute_canonical_forms(self._tensors)
        self._singular_values = s_list
        return self

    def move_center(self, target: int) -> MPS:
        """Shift the orthogonality center incrementally from ``self.center`` to ``target``."""
        if not (0 <= target < self.L):
            raise ValueError(f"target must satisfy 0 <= target < {self.L}, got {target}")
        cur = self._center
        while cur < target:
            shift_right_step(self._tensors, cur)
            cur += 1
        while cur > target:
            shift_left_step(self._tensors, cur)
            cur -= 1
        self._center = target
        return self

    def compress(
        self,
        *,
        max_bond_dim: int | None = None,
        svd_min: float = 0.0,
        normalize: bool = True,
    ) -> float:
        r"""Compress the MPS via right-to-left QR and left-to-right truncated SVD.

        Parameters
        ----------
        max_bond_dim : int or None, optional
            Maximum retained bond dimension.
        svd_min : float, optional
            Relative singular-value cutoff (retains :math:`s_k > \mathrm{svd\_min}\cdot s_0`).
        normalize : bool, optional
            If ``True`` (default), renormalize to unit 2-norm after truncation.

        Returns
        -------
        float
            Scale-invariant relative truncation error
            :math:`\sum_b \epsilon_b / \lVert \psi \rVert^2`.
        """
        if self.L == 1:
            self.canonicalize(center=0, normalize=normalize)
            return 0.0
        init_norm_sq = self._norm**2
        work = canonical_sweep_right_to_left(self._tensors, 0)
        total_trunc = 0.0
        for i in range(self.L - 1):
            vl, d, vr = work[i].shape
            u, s, vh, err = svd_truncate(
                work[i].reshape(vl * d, vr),
                max_bond_dim=max_bond_dim,
                svd_min=svd_min,
                normalize=False,
            )
            total_trunc += err
            work[i] = u.reshape(vl, d, len(s))
            c_mat = s[:, None] * vh
            work[i + 1] = np.tensordot(c_mat, work[i + 1], axes=([1], [0]))
        last_norm = float(np.linalg.norm(work[-1]))
        if normalize:
            if last_norm <= _ZERO_NORM_TOL:
                raise ValueError(f"Compressed MPS has near-zero norm ({last_norm:.3e})")
            work[-1] = work[-1] / last_norm
            self._norm = 1.0
        else:
            self._norm = last_norm
        self._tensors = work
        self._center = self.L - 1
        # Recompute exact Schmidt spectra on the final compressed state (not stale pre-truncation).
        _, _, _, s_list = compute_canonical_forms(self._tensors)
        self._singular_values = s_list
        return float(total_trunc / init_norm_sq) if init_norm_sq > 0.0 else 0.0

    def overlap(self, other: MPS) -> complex | float:
        r"""Compute the inner product :math:`\langle \mathrm{self} \vert \mathrm{other} \rangle`."""
        if self.dims != other.dims:
            raise ValueError(f"MPS dimension mismatch: {self.dims} vs {other.dims}")
        dtype = promote_dtype(self._tensors[0], other._tensors[0])
        env = np.ones((1, 1), dtype=dtype)
        for i in range(self.L):
            a_bra = np.conj(self._tensors[i])
            a_ket = other._tensors[i]
            tmp = np.tensordot(env, a_ket, axes=([1], [0]))
            env = np.tensordot(a_bra, tmp, axes=([0, 1], [0, 1]))
        val = complex(env[0, 0])
        return val if is_complex_dtype(dtype) else float(val.real)

    def to_statevector(self) -> np.ndarray:
        """Contract the MPS into a dense 1D statevector of length :math:`\\prod_i d_i`."""
        acc = self._tensors[0]
        for i in range(1, self.L):
            acc = np.tensordot(acc, self._tensors[i], axes=([-1], [0]))
        return acc.reshape(-1).copy()

    def copy(self) -> MPS:
        """Return a deep copy of this MPS preserving canonical form, Schmidt spectra, and norm."""
        return MPS._from_trusted_canonical(
            self._sites, self._tensors, self._singular_values, self._center, self._norm
        )

    def astype(self, dtype: np.dtype | type) -> MPS:
        """Return a copy cast to ``float64`` or ``complex128`` (rejects lossy complex-to-real casts)."""
        target = np.dtype(dtype)
        if target not in (np.dtype(np.float64), np.dtype(np.complex128)):
            raise ValueError(f"MPS dtype must be float64 or complex128, got {target}")
        if not is_complex_dtype(target) and is_complex_dtype(self._dtype):
            max_im = max(float(np.max(np.abs(np.imag(t)))) for t in self._tensors)
            if max_im > 1e-14:
                raise ValueError(
                    f"Refusing lossy complex128 -> float64 cast (max |imag| = {max_im:.3e})"
                )
            new_tensors = [np.real(t).astype(np.float64, copy=True) for t in self._tensors]
        else:
            new_tensors = [t.astype(target, copy=True) for t in self._tensors]
        return MPS._from_trusted_canonical(
            self._sites, new_tensors, self._singular_values, self._center, self._norm
        )

    def add(
        self,
        other: MPS,
        *,
        alpha: float | complex = 1.0,
        beta: float | complex = 1.0,
        max_bond_dim: int | None = None,
        svd_min: float = 0.0,
        normalize: bool = False,
    ) -> MPS:
        r"""Form :math:`\alpha \lvert\mathrm{self}\rangle + \beta \lvert\mathrm{other}\rangle` via MPS direct sum.

        Parameters
        ----------
        other : MPS
            Second MPS with identical local dimensions.
        alpha, beta : float or complex, optional
            Scalar linear-combination weights.
        max_bond_dim : int or None, optional
            Optional maximum bond dimension after compression.
        svd_min : float, optional
            Optional relative singular-value cutoff.
        normalize : bool, optional
            If ``True``, normalize the resulting state (raises ``ValueError`` if cancelled).

        Returns
        -------
        MPS
            Canonical MPS representing the linear combination.
        """
        if self.dims != other.dims:
            raise ValueError(f"MPS dimension mismatch: {self.dims} vs {other.dims}")
        dtype = promote_dtype(self._tensors[0], other._tensors[0], alpha, beta)
        if self.L == 1:
            t0 = alpha * self._tensors[0].astype(dtype) + beta * other._tensors[0].astype(dtype)
            return MPS(self._sites, [t0], normalize=normalize)

        out: list[np.ndarray] = []
        for i in range(self.L):
            a = self._tensors[i].astype(dtype)
            b = other._tensors[i].astype(dtype)
            if i == 0:
                t = np.concatenate([alpha * a, beta * b], axis=2)
            elif i == self.L - 1:
                t = np.concatenate([a, b], axis=0)
            else:
                vla, d, vra = a.shape
                vlb, _, vrb = b.shape
                t = np.zeros((vla + vlb, d, vra + vrb), dtype=dtype)
                t[:vla, :, :vra] = a
                t[vla:, :, vra:] = b
            out.append(t)
        res = MPS(self._sites, out, normalize=normalize)
        if max_bond_dim is not None or svd_min > 0.0:
            res.compress(max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=normalize)
        return res

    @classmethod
    def from_product(
        cls,
        sites: Sequence[Site],
        states: Sequence[int | np.ndarray],
        *,
        dtype: np.dtype | type | None = None,
        normalize: bool = True,
    ) -> MPS:
        r"""Construct a bond-dimension-1 product MPS from basis indices or local statevectors.

        Parameters
        ----------
        sites : Sequence[Site]
            Local Hilbert spaces.
        states : Sequence[int or np.ndarray]
            Per-site basis index ``0 <= k < d_i`` or local statevector of shape ``(d_i,)``.
        dtype : dtype or None, optional
            Explicit scalar type; inferred from ``states`` when ``None`` (rejects lossy
            complex-to-real casts).
        normalize : bool, optional
            Whether to normalize the product state to unit 2-norm.

        Returns
        -------
        MPS
            Canonical bond-dimension-1 product state.
        """
        if len(sites) != len(states):
            raise ValueError(f"Expected {len(sites)} site states, got {len(states)}")
        vecs: list[np.ndarray] = []
        for i, (site, st) in enumerate(zip(sites, states, strict=True)):
            if isinstance(st, (int, np.integer)):
                idx = int(st)
                if not (0 <= idx < site.dim):
                    raise IndexError(
                        f"State index {idx} out of range for site {i} (dim={site.dim})"
                    )
                v = np.zeros(site.dim, dtype=np.float64)
                v[idx] = 1.0
                vecs.append(v)
            else:
                v = np.asarray(st)
                if v.shape != (site.dim,):
                    raise ValueError(
                        f"Site {i} state vector has shape {v.shape}, expected ({site.dim},)"
                    )
                vecs.append(v)
        inferred = promote_dtype(*vecs)
        if dtype is None:
            eff_dtype = inferred
        else:
            eff_dtype = np.dtype(dtype)
            if not is_complex_dtype(eff_dtype) and is_complex_dtype(inferred):
                max_im = max(float(np.max(np.abs(np.imag(v)))) for v in vecs)
                if max_im > 1e-14:
                    raise ValueError(
                        f"Refusing lossy complex -> {eff_dtype} cast in from_product "
                        f"(max |imag| = {max_im:.3e})"
                    )
                vecs = [np.real(v) for v in vecs]
        tensors = [
            v.astype(eff_dtype).reshape(1, site.dim, 1) for site, v in zip(sites, vecs, strict=True)
        ]
        return cls(sites, tensors, center=0, normalize=normalize)

    @classmethod
    def from_statevector(
        cls,
        sites: Sequence[Site],
        statevector: np.ndarray,
        *,
        max_bond_dim: int | None = None,
        svd_min: float = 0.0,
        normalize: bool = True,
    ) -> MPS:
        r"""Decompose a dense statevector of length :math:`\prod_i d_i` into a canonical MPS."""
        mps, _ = _statevector_to_mps_with_err(
            sites, statevector, max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=normalize
        )
        return mps

    def save(self, path: str | Path) -> None:
        """Persist this MPS to a versioned HDF5 checkpoint (``schema_version=1``)."""
        save_mps_h5(
            path, self._sites, self._tensors, self._singular_values, self._center, self._norm
        )

    @classmethod
    def load(cls, path: str | Path, *, sites: Sequence[Site] | None = None) -> MPS:
        """Load an :class:`MPS` from a versioned HDF5 checkpoint."""
        loaded_sites, tensors, s_vals, center, norm = load_mps_h5(path, sites=sites)
        return cls._from_trusted_canonical(loaded_sites, tensors, s_vals, center, norm)

    def __repr__(self) -> str:
        return (
            f"MPS(L={self.L}, dims={self.dims}, max_bond_dim={self.max_bond_dim}, "
            f"dtype={self._dtype.name}, norm={self._norm:.6g})"
        )
