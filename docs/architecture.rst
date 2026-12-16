Architecture & Contracts
========================

``cirten`` enforces a strict separation between its backend-agnostic tensor-network
intermediate representation (IR) and numerical execution backends:

- **Canonical dense IR:** :class:`~cirten.Site`, :class:`~cirten.MPS`,
  :class:`~cirten.MPO`, and :class:`~cirten.MPOBuilder` store pure NumPy arrays
  (``float64`` and ``complex128``) with versioned HDF5 persistence
  (``schema_version = 1``).
- **Isolated backend seam:** ``physics-tenpy`` is confined solely to
  ``cirten/backends/tenpy.py`` (enforced by automated AST architecture tests) and is
  lazily imported so ``import cirten`` never loads TeNPy until a backend call executes.
- **MPDO & Abelian-symmetry readiness:** :class:`~cirten.MPO` natively supports
  non-Hermitian and complex operators plus :meth:`~cirten.MPO.dagger` for future matrix
  product density operators (MPDOs); :class:`~cirten.MPS` tracks explicit norm and
  ``normalize=False``; :class:`~cirten.Site` preserves ``leg_dims`` and ``charges``
  metadata; and :class:`~cirten.MPOBuilder` records decoupled term IRs before tensor
  assembly.
- **Energy-variance diagnostics:** Every :class:`~cirten.StateResult` carries an exact,
  un-retruncated MPO energy variance :math:`\operatorname{Var}_H(\psi)`, truncation
  error, bond dimensions, and von Neumann entanglement entropies, with a second-order
  high-energy error estimate via :meth:`~cirten.StateResult.high_energy_error_bound`.
