CirTeN — Superconducting Circuit Tensor Networks
================================================

**CirTeN** (``cirten``) is a focused Python tensor-network package for many-body
Hamiltonians in superconducting circuits, including Josephson junction arrays,
qubit lattices, and quantum error correction (QEC).

Core Capabilities
-----------------

- **Model building:** Construct Hamiltonians from spins, bosonic modes, or
  superconducting circuit subsystems with local, dense two-body, and multi-site
  terms (:class:`~cirten.Site`, :class:`~cirten.MPOBuilder`).
- **Many-body solvers:** Compute ground, low-lying, and targeted interior
  eigenstates (:func:`~cirten.dmrg`), collective excitations
  (:func:`~cirten.tangent_excitations`), real-time dynamics and spectral
  densities (:func:`~cirten.tdvp`, :func:`~cirten.spectral_function`), and
  small-system exact checks (:func:`~cirten.exact_diag`).
- **Analysis & lattice ordering:** Evaluate expectation values, correlators,
  entanglement entropy, bare-state overlaps, effective Pauli crosstalk
  Hamiltonians, and bandwidth-minimizing 1D site orderings (:doc:`api/analysis`).
- **Circuit simulator interop:** Optional lazy adapters for ``scqubits``,
  ``qutip``, and ``dynamiqs``, plus a stateful bias-sweep solver wrapper
  (:doc:`api/interop`).

.. toctree::
   :maxdepth: 2
   :caption: User Guides

   quickstart
   guides/cqed
   guides/qec
   architecture

.. toctree::
   :maxdepth: 2
   :caption: Benchmarks & Validation

   benchmarks/index

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/core
   api/solvers
   api/analysis
   api/interop
