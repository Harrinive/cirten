r"""General finite Matrix Product Operator (MPO) and decoupled term-IR builder.

Supports real (``float64``) and complex (``complex128``), Hermitian and non-Hermitian
MPOs so the same IR serves both Hamiltonian eigensolvers and future MPDO/Lindblad
superoperators.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from pathlib import Path

import numpy as np

from ._io import load_mpo_h5, save_mpo_h5
from ._mpo_build import (
    BilinearTerm,
    CellMPOTerm,
    StringTerm,
    assemble_dense_mpo,
    compress_mpo_tensors,
    validate_cell_mpo_tensors,
    validate_mpo_tensors,
)
from ._ops import (
    apply_mpo_to_statevector,
    is_complex_dtype,
    mpo_norm_sq_expectation,
    promote_dtype,
    step_left_env,
)
from .mps import MPS
from .site import Site

__all__ = ["MPO", "MPOBuilder"]


class MPO:
    r"""General finite open-boundary Matrix Product Operator.

    Site tensors follow ``W[i]`` of shape ``(wL, wR, p_bra, p_ket)``. Non-Hermitian and
    ``complex128`` MPOs are supported natively; Hermiticity is verified only inside
    Hermitian eigensolvers.

    Parameters
    ----------
    sites : Sequence[Site]
        Local Hilbert spaces along the 1D chain.
    tensors : Sequence[np.ndarray]
        MPO tensors of shape ``(wL, wR, d_i, d_i)`` with ``wL[0] == 1`` and ``wR[-1] == 1``.
    energy_offset : float, optional
        Constant scalar energy offset carried alongside the MPO (default ``0.0``).
    channel_ranks : dict[str, int] or None, optional
        Optional diagnostic record of bilinear SVD channel ranks from :class:`MPOBuilder`.
    """

    def __init__(
        self,
        sites: Sequence[Site],
        tensors: Sequence[np.ndarray],
        *,
        energy_offset: float = 0.0,
        channel_ranks: dict[str, int] | None = None,
    ) -> None:
        self._sites = tuple(s.copy() for s in sites)
        self._tensors, self._dtype = validate_mpo_tensors(self._sites, tensors)
        self._energy_offset = float(energy_offset)
        self._channel_ranks = dict(channel_ranks or {})

    @property
    def L(self) -> int:
        """Number of sites."""
        return len(self._sites)

    @property
    def sites(self) -> tuple[Site, ...]:
        """Tuple of local :class:`Site` descriptors."""
        return self._sites

    @property
    def dims(self) -> tuple[int, ...]:
        """Tuple of local physical dimensions."""
        return tuple(s.dim for s in self._sites)

    @property
    def bond_dims(self) -> tuple[int, ...]:
        """Internal MPO bond dimensions ``(D_1, ..., D_{L-1})``."""
        return tuple(int(self._tensors[i].shape[1]) for i in range(self.L - 1))

    @property
    def max_bond_dim(self) -> int:
        """Maximum MPO bond dimension across all internal bonds."""
        return max(self.bond_dims, default=1)

    @property
    def dtype(self) -> np.dtype:
        """Scalar data type (``float64`` or ``complex128``)."""
        return self._dtype

    @property
    def energy_offset(self) -> float:
        """Constant scalar energy offset carried by this MPO."""
        return self._energy_offset

    @property
    def channel_ranks(self) -> dict[str, int]:
        """Diagnostic SVD ranks of bilinear channels built by :class:`MPOBuilder`."""
        return dict(self._channel_ranks)

    def site_tensor(self, site: int) -> np.ndarray:
        """Return a copy of the MPO tensor ``(wL, wR, p_bra, p_ket)`` at ``site``."""
        return self._tensors[site].copy()

    def to_dense_tensors(self) -> list[np.ndarray]:
        """Return copies of all MPO site tensors."""
        return [w.copy() for w in self._tensors]

    def with_offset(self, energy_offset: float) -> MPO:
        """Return a copy of this MPO with an updated ``energy_offset``."""
        return MPO(
            self._sites,
            self._tensors,
            energy_offset=energy_offset,
            channel_ranks=self._channel_ranks,
        )

    def dagger(self) -> MPO:
        r"""Return the Hermitian adjoint MPO :math:`W^\dagger`."""
        dag_tensors = [np.conj(np.transpose(w, (0, 1, 3, 2))) for w in self._tensors]
        return MPO(
            self._sites,
            dag_tensors,
            energy_offset=self._energy_offset,
            channel_ranks=self._channel_ranks,
        )

    def is_hermitian(self, *, tol: float = 1e-10, n_probes: int = 6) -> bool:
        r"""Check whether this MPO is Hermitian within ``tol``.

        Uses exact dense verification when :math:`\prod_i d_i \le 512`. For larger chains,
        evaluates :math:`\operatorname{Im}\langle \psi \vert H \vert \psi \rangle = 0` on
        deterministic random complex product states (which is exact by polarization with
        unit spectator overlaps and zero exponential decay in :math:`L`).
        """
        total_dim = prod(self.dims)
        if total_dim <= 512:
            h_mat = self.to_dense_matrix(include_offset=False)
            scale = max(float(np.max(np.abs(h_mat))), 1.0)
            return bool(np.max(np.abs(h_mat - h_mat.conj().T)) <= tol * scale)

        rng = np.random.default_rng(12345)
        for _ in range(n_probes):
            vecs = [rng.normal(size=d) + 1j * rng.normal(size=d) for d in self.dims]
            psi = MPS.from_product(self._sites, vecs, normalize=True)
            val = complex(self.expectation(psi, include_offset=False))
            if abs(val.imag) > tol * max(abs(val), 1.0):
                return False
        return True

    def to_dense_matrix(self, *, include_offset: bool = False) -> np.ndarray:
        """Contract the MPO into a dense ``(D_tot, D_tot)`` matrix (for small systems)."""
        total_dim = prod(self.dims)
        mat = np.empty((total_dim, total_dim), dtype=self._dtype)
        eye = np.eye(total_dim, dtype=self._dtype)
        for col in range(total_dim):
            mat[:, col] = apply_mpo_to_statevector(self._tensors, eye[:, col], self.dims)
        if include_offset and self._energy_offset != 0.0:
            mat = mat + self._energy_offset * np.eye(total_dim, dtype=self._dtype)
        return mat

    def expectation(
        self, psi: MPS, *, bra: MPS | None = None, include_offset: bool = False
    ) -> complex | float:
        r"""Compute :math:`\langle \mathrm{bra} \vert H \vert \psi \rangle` exactly (default ``bra = psi``)."""
        bra_mps = psi if bra is None else bra
        if psi.dims != self.dims or bra_mps.dims != self.dims:
            raise ValueError("MPS dimensions do not match MPO dimensions")
        dtype = promote_dtype(psi.site_tensor(0), bra_mps.site_tensor(0), *self._tensors)
        env = np.ones((1, 1, 1), dtype=dtype)
        for i in range(self.L):
            env = step_left_env(
                env,
                bra_mps.site_tensor(i).astype(dtype, copy=False),
                self._tensors[i].astype(dtype, copy=False),
                psi.site_tensor(i).astype(dtype, copy=False),
            )
        val = complex(env[0, 0, 0])
        if include_offset and self._energy_offset != 0.0:
            val += self._energy_offset * complex(bra_mps.overlap(psi))
        return val if is_complex_dtype(dtype) else float(val.real)

    def variance(self, psi: MPS) -> float:
        r"""Compute exact variance :math:`\langle \psi \vert H^\dagger H \vert \psi \rangle - \lvert \langle \psi \vert H \vert \psi \rangle \rvert^2` without re-truncating ``psi``."""
        norm_sq = float(np.real(psi.overlap(psi)))
        if norm_sq == 0.0:
            return 0.0
        h_exp = complex(self.expectation(psi, include_offset=False)) / norm_sq
        h2_exp = mpo_norm_sq_expectation(self._tensors, psi.to_dense_tensors()) / norm_sq
        return float(max(h2_exp - abs(h_exp) ** 2, 0.0))

    def apply(
        self,
        psi: MPS,
        *,
        max_bond_dim: int | None = None,
        svd_min: float = 0.0,
        normalize: bool = False,
        include_offset: bool = False,
    ) -> MPS:
        r"""Apply this MPO to ``psi`` (exact direct product plus optional SVD compression).

        Parameters
        ----------
        psi : MPS
            Input state with matching local dimensions.
        max_bond_dim : int or None, optional
            Maximum bond dimension for optional post-application compression.
        svd_min : float, optional
            Relative singular-value cutoff for optional compression.
        normalize : bool, optional
            If ``True``, normalize the output state to unit 2-norm (default ``False``).
        include_offset : bool, optional
            If ``True``, add ``energy_offset * psi`` to the result (default ``False``).

        Returns
        -------
        MPS
            Canonical MPS representing :math:`H \lvert \psi \rangle`.
        """
        if psi.dims != self.dims:
            raise ValueError(f"Dimension mismatch: MPO {self.dims} vs MPS {psi.dims}")
        dtype = promote_dtype(psi.site_tensor(0), *self._tensors)
        out_tensors: list[np.ndarray] = []
        for i in range(self.L):
            w = self._tensors[i].astype(dtype, copy=False)
            a = psi.site_tensor(i).astype(dtype, copy=False)
            t = np.tensordot(w, a, axes=([3], [1]))
            wl, wr, d, vl, vr = t.shape
            out_tensors.append(np.transpose(t, (0, 3, 2, 1, 4)).reshape(wl * vl, d, wr * vr))
        res = MPS(self._sites, out_tensors, normalize=False)
        if include_offset and self._energy_offset != 0.0:
            res = res.add(psi, alpha=1.0, beta=self._energy_offset, normalize=False)
        if max_bond_dim is not None or svd_min > 0.0:
            res.compress(max_bond_dim=max_bond_dim, svd_min=svd_min, normalize=normalize)
        elif normalize:
            res.canonicalize(center=0, normalize=True)
        return res

    def compress(self, *, rtol: float = 1e-13, abs_tol: float = 1e-14) -> MPO:
        """Return a bond-compressed copy of this MPO within tolerances ``(rtol, abs_tol)``."""
        comp = compress_mpo_tensors(self._tensors, rtol=rtol, abs_tol=abs_tol)
        return MPO(
            self._sites,
            comp,
            energy_offset=self._energy_offset,
            channel_ranks=self._channel_ranks,
        )

    def save(self, path: str | Path) -> None:
        """Persist this MPO to a versioned HDF5 file."""
        save_mpo_h5(path, self._sites, self._tensors, self._energy_offset, self._channel_ranks)

    @classmethod
    def load(cls, path: str | Path, *, sites: Sequence[Site] | None = None) -> MPO:
        """Load an :class:`MPO` from a versioned HDF5 file."""
        loaded_sites, tensors, offset, ranks = load_mpo_h5(path, sites=sites)
        return cls(loaded_sites, tensors, energy_offset=offset, channel_ranks=ranks)

    def __repr__(self) -> str:
        return (
            f"MPO(L={self.L}, dims={self.dims}, max_bond_dim={self.max_bond_dim}, "
            f"dtype={self._dtype.name}, offset={self._energy_offset:.6g})"
        )


class MPOBuilder:
    r"""Decoupled Hamiltonian / operator term IR assembling minimal-bond-dimension :class:`MPO` objects.

    Records local terms, dense bilinear coupling matrices (factorized via sequential SVD
    with both relative and absolute roundoff floors), arbitrary multi-site operator
    strings (multi-mode Josephson cosines, QEC stabilizer plaquettes), and intra-cell
    block MPOs.

    Parameters
    ----------
    sites : Sequence[Site]
        Ordered local Hilbert spaces along the 1D chain.
    """

    def __init__(self, sites: Sequence[Site]) -> None:
        if len(sites) == 0:
            raise ValueError("MPOBuilder requires at least one site")
        self._sites = tuple(s.copy() for s in sites)
        self._local_ops: list[np.ndarray | None] = [None] * len(self._sites)
        self._bilinears: list[BilinearTerm] = []
        self._strings: list[StringTerm] = []
        self._cells: list[CellMPOTerm] = []
        self._scalar_offset: float = 0.0

    @property
    def L(self) -> int:
        """Number of sites."""
        return len(self._sites)

    def add_local(
        self, site: int, operator: str | np.ndarray, coeff: float | complex = 1.0
    ) -> MPOBuilder:
        """Add a single-site term ``coeff * operator`` at ``site``."""
        if not (0 <= site < self.L):
            raise IndexError(f"site must be in [0, {self.L}), got {site}")
        if coeff == 0:
            return self
        mat = coeff * self._sites[site].op(operator)
        cur = self._local_ops[site]
        self._local_ops[site] = mat.copy() if cur is None else (cur + mat)
        return self

    def add_local_energies(self, *, shift_ground: bool = True) -> MPOBuilder:
        """Add ``diag(site.evals)`` for every site with ``evals`` set (optionally shifting ground offset)."""
        for i, site in enumerate(self._sites):
            ev = site.evals
            if ev is None:
                continue
            e0 = float(ev[0]) if shift_ground else 0.0
            self._scalar_offset += e0
            self.add_local(i, np.diag(ev - e0))
        return self

    def add_bilinear(
        self,
        matrix: np.ndarray,
        op_left: str | Sequence[np.ndarray],
        op_right: str | Sequence[np.ndarray] | None = None,
        *,
        coeff: float | complex = 1.0,
        include_diagonal: bool = False,
        add_hc: bool = False,
        label: str = "",
    ) -> MPOBuilder:
        r"""Add a pairwise coupling channel :math:`\sum_{i \neq j} c M_{ij} A_i B_j` (+ optional h.c.).

        Both upper-triangular (``i < j``) and lower-triangular (``i > j``) entries of
        ``matrix`` are honored: for upper-triangular input ``M = np.triu(M, 1)``, this
        encodes :math:`\sum_{i < j} c M_{ij} A_i B_j`; for full symmetric ``M``, pass
        ``coeff = 0.5`` to encode :math:`\tfrac{1}{2}\sum_{i \neq j} M_{ij} A_i B_j`.

        Parameters
        ----------
        matrix : np.ndarray
            Square ``(L, L)`` coupling matrix.
        op_left : str or Sequence[np.ndarray]
            Operator name or per-site matrix list for :math:`A_i`.
        op_right : str, Sequence[np.ndarray], or None, optional
            Operator for :math:`B_j`; defaults to ``op_left``.
        coeff : float or complex, optional
            Scalar multiplier.
        include_diagonal : bool, optional
            If ``True``, fold diagonal terms :math:`c M_{ii} A_i B_i` into local terms.
        add_hc : bool, optional
            If ``True``, also add the Hermitian conjugate channel.
        label : str, optional
            Diagnostic channel name recorded in ``MPO.channel_ranks``.

        Returns
        -------
        MPOBuilder
            Self for fluent chaining.
        """
        arr = np.asarray(matrix)
        if arr.shape != (self.L, self.L):
            raise ValueError(f"Expected ({self.L}, {self.L}) matrix, got {arr.shape}")
        scaled = coeff * arr
        active_l = np.any(scaled != 0, axis=1)
        active_r = np.any(scaled != 0, axis=0)
        ops_l = self._resolve_site_ops(op_left, active=active_l)
        same_op = op_right is None or (isinstance(op_left, str) and op_right == op_left)
        ops_r = ops_l if op_right is None else self._resolve_site_ops(op_right, active=active_r)

        if include_diagonal:
            for i in range(self.L):
                if scaled[i, i] != 0:
                    term_i = scaled[i, i] * (ops_l[i] @ ops_r[i])
                    if add_hc:
                        term_i = term_i + term_i.conj().T
                    self.add_local(i, term_i)

        upper = np.triu(scaled, k=1)
        lower_t = np.triu(scaled.T, k=1)
        ch_base = label or (
            op_left if isinstance(op_left, str) else f"bilinear_{len(self._bilinears)}"
        )
        if same_op:
            combined = upper + lower_t
            self._append_bilinear_term(combined, ops_l, ops_r, ch_base, add_hc=add_hc)
        else:
            if np.any(upper != 0):
                self._append_bilinear_term(upper, ops_l, ops_r, ch_base, add_hc=add_hc)
            if np.any(lower_t != 0):
                self._append_bilinear_term(lower_t, ops_r, ops_l, f"{ch_base}_tr", add_hc=add_hc)
        return self

    def add_string(
        self,
        factors: Sequence[tuple[int, str | np.ndarray]],
        coeff: float | complex = 1.0,
        *,
        add_hc: bool = False,
    ) -> MPOBuilder:
        r"""Add an arbitrary multi-site operator product :math:`c \prod_k O^{(k)}_{i_k}` (+ optional h.c.).

        Parameters
        ----------
        factors : Sequence[tuple[int, str or np.ndarray]]
            List of ``(site_index, operator)`` pairs; repeated site indices are multiplied
            in left-to-right order.
        coeff : float or complex, optional
            Scalar coefficient multiplying the operator string.
        add_hc : bool, optional
            If ``True``, also add the Hermitian conjugate string.

        Returns
        -------
        MPOBuilder
            Self for fluent chaining.
        """
        if coeff == 0:
            return self
        if not factors:
            delta = complex(coeff + np.conj(coeff)) if add_hc else complex(coeff)
            if abs(delta.imag) > 1e-14:
                raise ValueError(
                    f"Empty string with non-real constant {delta!r} cannot be stored in real energy_offset"
                )
            self._scalar_offset += float(delta.real)
            return self
        collapsed: dict[int, np.ndarray] = {}
        for site_idx, op_spec in factors:
            if not (0 <= site_idx < self.L):
                raise IndexError(f"site {site_idx} out of range for L={self.L}")
            mat = self._sites[site_idx].op(op_spec)
            collapsed[site_idx] = mat if site_idx not in collapsed else (collapsed[site_idx] @ mat)
        ordered = tuple((i, collapsed[i]) for i in sorted(collapsed))
        self._append_single_string(ordered, complex(coeff))
        if add_hc:
            hc_ordered = tuple((i, mat.conj().T) for i, mat in ordered)
            self._append_single_string(hc_ordered, complex(np.conj(coeff)))
        return self

    def add_cell_mpo(self, start_site: int, tensors: Sequence[np.ndarray]) -> MPOBuilder:
        """Add a strictly intra-cell MPO acting on contiguous sites ``[start_site .. start_site + m - 1]``."""
        checked = validate_cell_mpo_tensors(self._sites, start_site, tensors)
        if len(checked) == 1:
            self.add_local(start_site, checked[0][0, 0])
        else:
            self._cells.append(CellMPOTerm(start_site, checked))
        return self

    def build(
        self,
        *,
        rtol: float = 1e-13,
        abs_tol: float = 1e-14,
        compress: bool = False,
        energy_offset: float = 0.0,
    ) -> MPO:
        """Assemble the accumulated term IR into a dense :class:`MPO`."""
        w_arrays, ranks = assemble_dense_mpo(
            self._sites,
            self._local_ops,
            self._bilinears,
            self._strings,
            self._cells,
            rtol=rtol,
            abs_tol=abs_tol,
        )
        if compress and self.L > 1:
            w_arrays = compress_mpo_tensors(w_arrays, rtol=rtol, abs_tol=abs_tol)
        return MPO(
            self._sites,
            w_arrays,
            energy_offset=self._scalar_offset + float(energy_offset),
            channel_ranks=ranks,
        )

    def _unique_label(self, base: str) -> str:
        existing = {b.label for b in self._bilinears}
        if base not in existing:
            return base
        idx = 2
        while f"{base}_{idx}" in existing:
            idx += 1
        return f"{base}_{idx}"

    def _append_bilinear_term(
        self,
        upper: np.ndarray,
        ops_l: tuple[np.ndarray, ...],
        ops_r: tuple[np.ndarray, ...],
        base_label: str,
        *,
        add_hc: bool,
    ) -> None:
        self._bilinears.append(BilinearTerm(upper, ops_l, ops_r, self._unique_label(base_label)))
        if add_hc:
            ops_l_d = tuple(op.conj().T for op in ops_l)
            ops_r_d = tuple(op.conj().T for op in ops_r)
            self._bilinears.append(
                BilinearTerm(
                    np.conj(upper), ops_l_d, ops_r_d, self._unique_label(f"{base_label}_hc")
                )
            )

    def _resolve_site_ops(
        self, spec: str | Sequence[np.ndarray], *, active: np.ndarray | None = None
    ) -> tuple[np.ndarray, ...]:
        if isinstance(spec, str):
            out: list[np.ndarray] = []
            for i, site in enumerate(self._sites):
                if active is not None and not active[i] and not site.has_op(spec):
                    out.append(np.zeros((site.dim, site.dim), dtype=np.float64))
                else:
                    out.append(site.op(spec))
            return tuple(out)
        if len(spec) != self.L:
            raise ValueError(f"Expected {self.L} site operators, got {len(spec)}")
        return tuple(site.op(mat) for site, mat in zip(self._sites, spec, strict=True))

    def _append_single_string(
        self, ordered: tuple[tuple[int, np.ndarray], ...], coeff: complex
    ) -> None:
        if len(ordered) == 1:
            site_idx, mat = ordered[0]
            c = coeff if coeff.imag != 0.0 else float(coeff.real)
            self.add_local(site_idx, mat, coeff=c)
        else:
            self._strings.append(StringTerm(coeff, ordered))
