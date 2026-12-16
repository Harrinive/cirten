r"""Commuting local Hilbert-space descriptor for superconducting circuits and lattice models."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

import numpy as np

__all__ = ["Site"]


def _validate_charges(dim: int, charges: Mapping[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    """Validate optional per-basis-state Abelian charge/parity labels."""
    if charges is None:
        return {}
    out: dict[str, np.ndarray] = {}
    for key, vals in charges.items():
        if "/" in str(key):
            raise ValueError(f"Charge name {key!r} must not contain '/'")
        arr = np.asarray(vals)
        if arr.shape != (dim,):
            raise ValueError(f"Charge array {key!r} must have shape ({dim},), got {arr.shape}")
        out[str(key)] = arr.copy()
    return out


def _validate_leg_dims(dim: int, leg_dims: tuple[int, ...] | None) -> tuple[int, ...] | None:
    """Validate optional composite physical-leg factorization (e.g. MPDO ``(d, d)``)."""
    if leg_dims is None:
        return None
    dims = tuple(int(x) for x in leg_dims)
    if not dims or any(x <= 0 for x in dims) or prod(dims) != dim:
        raise ValueError(f"leg_dims={dims} must be positive integers with product equal to {dim}")
    return dims


class Site:
    r"""Commuting local Hilbert space with named dense operators and symmetry/leg metadata.

    Each site represents a single mode (fluxonium, transmon, oscillator, spin, or
    vectorized local space) of finite dimension :math:`d`. Standard identity ``"I"`` and
    level-index ``"num"`` operators are registered automatically, together with ``"h_loc"``
    when bare local eigenenergies ``evals`` are provided.

    Parameters
    ----------
    dim : int
        Local Hilbert-space dimension :math:`d \ge 1`.
    operators : Mapping[str, np.ndarray] or None, optional
        Named dense local operators, each of shape ``(dim, dim)``.
    evals : np.ndarray or None, optional
        Optional bare local energies of shape ``(dim,)`` (in Hamiltonian energy units).
    name : str, optional
        Human-readable label for this site (e.g., ``"q0"``, ``"bus"``, ``"spin"``).
    charges : Mapping[str, np.ndarray] or None, optional
        Optional per-basis-state quantum-number labels of shape ``(dim,)`` (e.g.,
        ``{"parity": ...}`` or ``{"n": ...}``), preserved for parity-aware probing and
        future Abelian block-sparse backends.
    leg_dims : tuple[int, ...] or None, optional
        Optional composite physical-leg dimensions whose product equals ``dim`` (e.g.,
        ``(d, d)`` for vectorized density matrices or ``(d_phys, d_anc)`` purifications).
    """

    def __init__(
        self,
        dim: int,
        operators: Mapping[str, np.ndarray] | None = None,
        *,
        evals: np.ndarray | None = None,
        name: str = "",
        charges: Mapping[str, np.ndarray] | None = None,
        leg_dims: tuple[int, ...] | None = None,
    ) -> None:
        if int(dim) < 1:
            raise ValueError(f"Site dimension must be >= 1, got {dim}")
        self._dim = int(dim)
        self._name = str(name)
        self._charges = _validate_charges(self._dim, charges)
        self._leg_dims = _validate_leg_dims(self._dim, leg_dims)

        self._evals: np.ndarray | None = None
        if evals is not None:
            ev = np.asarray(evals, dtype=np.float64)
            if ev.shape != (self._dim,):
                raise ValueError(f"evals must have shape ({self._dim},), got {ev.shape}")
            self._evals = ev.copy()

        self._operators: dict[str, np.ndarray] = {
            "I": np.eye(self._dim, dtype=np.float64),
            "num": np.diag(np.arange(self._dim, dtype=np.float64)),
        }
        if self._evals is not None:
            self._operators["h_loc"] = np.diag(self._evals)

        if operators is not None:
            for op_name, mat in operators.items():
                if "/" in str(op_name):
                    raise ValueError(f"Operator name {op_name!r} must not contain '/'")
                arr = np.asarray(mat)
                if arr.shape != (self._dim, self._dim):
                    raise ValueError(
                        f"Operator {op_name!r} has shape {arr.shape}, expected "
                        f"({self._dim}, {self._dim})"
                    )
                dtype = np.complex128 if np.iscomplexobj(arr) else np.float64
                self._operators[str(op_name)] = np.asarray(arr, dtype=dtype).copy()

    @property
    def dim(self) -> int:
        """Local Hilbert-space dimension."""
        return self._dim

    @property
    def name(self) -> str:
        """Human-readable site label."""
        return self._name

    @property
    def evals(self) -> np.ndarray | None:
        """Copy of bare local eigenenergies, or ``None`` if unset."""
        return None if self._evals is None else self._evals.copy()

    @property
    def charges(self) -> dict[str, np.ndarray]:
        """Copy of optional per-state quantum-number arrays."""
        return {k: v.copy() for k, v in self._charges.items()}

    @property
    def leg_dims(self) -> tuple[int, ...] | None:
        """Optional composite physical-leg dimensions."""
        return self._leg_dims

    @property
    def operator_names(self) -> tuple[str, ...]:
        """Names of all registered local operators."""
        return tuple(self._operators.keys())

    def has_op(self, name: str) -> bool:
        """Return ``True`` if an operator named ``name`` is registered on this site."""
        return name in self._operators

    def op(self, operator: str | np.ndarray) -> np.ndarray:
        r"""Resolve a registered operator name or dense array into a ``(dim, dim)`` matrix.

        Parameters
        ----------
        operator : str or np.ndarray
            Registered operator name or explicit ``(dim, dim)`` array.

        Returns
        -------
        np.ndarray
            Dense operator matrix of shape ``(dim, dim)``.
        """
        if isinstance(operator, str):
            if operator not in self._operators:
                avail = ", ".join(sorted(self._operators))
                raise KeyError(
                    f"Unknown operator {operator!r} on site {self._name!r}; available: {avail}"
                )
            return self._operators[operator].copy()
        arr = np.asarray(operator)
        if arr.shape != (self._dim, self._dim):
            raise ValueError(f"Expected operator shape ({self._dim}, {self._dim}), got {arr.shape}")
        dtype = np.complex128 if np.iscomplexobj(arr) else np.float64
        return np.asarray(arr, dtype=dtype).copy()

    def with_operators(self, operators: Mapping[str, np.ndarray]) -> Site:
        """Return a copy of this site with additional or updated named operators."""
        merged = {k: v.copy() for k, v in self._operators.items()}
        merged.update(operators)
        return Site(
            self._dim,
            operators=merged,
            evals=self._evals,
            name=self._name,
            charges=self._charges,
            leg_dims=self._leg_dims,
        )

    def copy(self) -> Site:
        """Return a deep copy of this site."""
        return Site(
            self._dim,
            operators=self._operators,
            evals=self._evals,
            name=self._name,
            charges=self._charges,
            leg_dims=self._leg_dims,
        )

    @classmethod
    def spin(cls, spin: float = 0.5, *, name: str = "") -> Site:
        r"""Construct a spin-:math:`S` site with basis ordered :math:`m = S, S-1, \dots, -S`.

        Registers ``"Sx"``, ``"Sy"``, ``"Sz"``, ``"Sp"``, ``"Sm"``, and for
        :math:`S = 1/2` additionally Pauli operators ``"X"``, ``"Y"``, ``"Z"`` together
        with ``charges["sz2"]`` (:math:`2m`) and ``charges["parity"]`` (:math:`\{0, 1\}`).

        Parameters
        ----------
        spin : float, optional
            Half-integer or integer spin quantum number :math:`S \ge 1/2`.
        name : str, optional
            Site label.

        Returns
        -------
        Site
            Spin site instance.
        """
        two_s = round(2.0 * spin)
        if two_s < 1 or abs(two_s - 2.0 * spin) > 1e-12:
            raise ValueError(f"spin must be a positive half-integer, got {spin}")
        dim = two_s + 1
        m_vals = np.array([spin - k for k in range(dim)], dtype=np.float64)
        sz = np.diag(m_vals)
        sp = np.zeros((dim, dim), dtype=np.float64)
        for k in range(dim - 1):
            m_low = m_vals[k + 1]
            sp[k, k + 1] = np.sqrt(spin * (spin + 1.0) - m_low * (m_low + 1.0))
        sm = sp.T.copy()
        sx = 0.5 * (sp + sm)
        sy = -0.5j * (sp - sm)

        ops: dict[str, np.ndarray] = {"Sx": sx, "Sy": sy, "Sz": sz, "Sp": sp, "Sm": sm}
        charges: dict[str, np.ndarray] = {"sz2": np.round(2.0 * m_vals).astype(np.int64)}
        if two_s == 1:
            ops["X"] = 2.0 * sx
            ops["Y"] = 2.0 * sy
            ops["Z"] = 2.0 * sz
            charges["parity"] = np.array([0, 1], dtype=np.int64)
        return cls(dim, operators=ops, name=name or f"spin_{spin:g}", charges=charges)

    @classmethod
    def boson(cls, dim: int, *, name: str = "") -> Site:
        r"""Construct a truncated bosonic Fock-space site of dimension ``dim``.

        Registers ``"a"``, ``"adag"``, ``"n"``, ``"n2"``, and canonical quadratures
        :math:`x = (a + a^\dagger)/\sqrt{2}` and :math:`p = i(a^\dagger - a)/\sqrt{2}`
        (with real skew-symmetric ``"p_real"`` :math:`= i p = (a - a^\dagger)/\sqrt{2}`),
        plus ``charges["n"]`` and ``charges["parity"]``.

        Parameters
        ----------
        dim : int
            Fock-space cutoff (number of states :math:`0, 1, \dots, \mathrm{dim}-1`).
        name : str, optional
            Site label.

        Returns
        -------
        Site
            Bosonic site instance.
        """
        if dim < 2:
            raise ValueError(f"Boson site requires dim >= 2, got {dim}")
        n_idx = np.arange(dim, dtype=np.float64)
        a = np.diag(np.sqrt(n_idx[1:]), k=1)
        adag = a.T.copy()
        n_op = np.diag(n_idx)
        n2_op = np.diag(n_idx * n_idx)
        x_op = (a + adag) / np.sqrt(2.0)
        p_real = (a - adag) / np.sqrt(2.0)
        p_op = 1j * (adag - a) / np.sqrt(2.0)
        ops = {
            "a": a,
            "adag": adag,
            "n": n_op,
            "n2": n2_op,
            "x": x_op,
            "p": p_op,
            "p_real": p_real,
        }
        charges = {
            "n": np.arange(dim, dtype=np.int64),
            "parity": np.arange(dim, dtype=np.int64) % 2,
        }
        return cls(dim, operators=ops, name=name or f"boson_{dim}", charges=charges)

    def __repr__(self) -> str:
        label = f", name={self._name!r}" if self._name else ""
        return f"Site(dim={self._dim}{label})"
