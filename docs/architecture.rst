Architecture & Contracts
========================

``cirten`` separates its backend-agnostic tensor-network intermediate representation (IR)
from numerical execution backends and external circuit simulators through four core
contracts.

Canonical IR & Conventions
--------------------------

- :class:`~cirten.Site`, :class:`~cirten.MPS`, :class:`~cirten.MPO`, and
  :class:`~cirten.MPOBuilder` store pure NumPy arrays (``float64`` and ``complex128``)
  with versioned HDF5 persistence (``schema_version = 1``).
- :class:`~cirten.MPO` supports general (potentially non-Hermitian and complex) finite
  operators with :meth:`~cirten.MPO.dagger`, :class:`~cirten.MPS` tracks an explicit
  ``norm`` (supporting ``normalize=False``), and :class:`~cirten.MPOBuilder` records
  decoupled term IRs before tensor assembly.
- Tensor index order is universal across the package: ``(vL, p, vR)`` for MPS site
  tensors and ``(wL, wR, p_bra, p_ket)`` for MPO site tensors.

Module Boundaries & Isolation
-----------------------------

- Imports follow a strict one-way layered DAG enforced automatically by AST checks in
  ``tests/test_architecture.py``, with a bounded top-level public API.
- ``physics-tenpy`` is confined solely to ``cirten/backends/tenpy.py``, is lazily
  imported only when a backend call executes, and never leaks onto public attributes of
  :class:`~cirten.MPS`, :class:`~cirten.MPO`, or result dataclasses.
- Optional simulator adapters (``scqubits``, ``qutip``, ``dynamiqs``) are isolated inside
  ``cirten/interop/`` and remain strictly lazy-imported.

Numerical Diagnostics & Certificates
------------------------------------

- Every :class:`~cirten.StateResult` reports an exact, un-retruncated MPO energy variance
  :math:`\mathrm{Var}_H(\psi) = \langle H^2\rangle - \langle H\rangle^2`, truncation
  error, bond dimensions, and von Neumann entanglement entropies, alongside a
  second-order high-energy error bound via
  :meth:`~cirten.StateResult.high_energy_error_bound`.
- Krylov and Block-Lanczos tangent-space solvers attach exact Ritz residuals, and
  bilinear MPO factorization applies both relative (``rtol``) and absolute (``abs_tol``)
  SVD roundoff floors so machine-epsilon noise never inflates MPO bond dimension.

Testing & Benchmark Verification
--------------------------------

- Public APIs and internal mathematical kernels are verified in ``tests/`` against
  independent oracles (round-trip, closed-form, algebraic identity, exact dense/ED, or
  cross-solver checks; forwarding tests are forbidden).
- New physical capabilities or dynamical regimes are additionally validated in
  ``benchmarks/`` using only the public API against published literature or exact
  analytical many-body results, while alternative solvers, backends, and site orderings
  for already-backed problems are verified against existing solvers and exact oracles.

For proposed future updates and roadmap items, see
`GitHub Issues <https://github.com/Harrinive/cirten/issues>`_.
