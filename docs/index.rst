CirTeN — Tensor Networks for Superconducting Circuits
=====================================================

**CirTeN** (``cirten``) is a focused Python tensor-network package for many-body
Hamiltonians in superconducting circuits, including Josephson junction arrays,
qubit lattices, and quantum error correction (QEC).

Installation
------------

``cirten`` requires Python 3.11 or newer. Install the core package from PyPI:

.. code-block:: bash

   pip install cirten

Optional extras add adapters for superconducting-circuit and pulse-control
simulators:

.. code-block:: bash

   # Superconducting-circuit and QuTiP adapters (scqubits, qutip)
   pip install "cirten[cqed]"

   # Pulse-level control manifold export (dynamiqs)
   pip install "cirten[control]"

   # All optional simulator adapters
   pip install "cirten[all]"

With ``uv``:

.. code-block:: bash

   uv add cirten

For local development from a source checkout, run ``uv sync`` in the repository
root.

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
  entanglement entropy, transition matrix elements, bare-state overlaps,
  effective Pauli crosstalk Hamiltonians, and bandwidth-minimizing 1D site
  orderings (:doc:`api/analysis`).
- **Circuit simulator interop:** Optional lazy adapters for ``scqubits``,
  ``qutip``, and ``dynamiqs``, plus a stateful bias-sweep solver wrapper
  (:doc:`api/interop`).

Minimal Example
---------------

Solve an 8-site critical transverse-field Ising chain with 1-site 3S DMRG,
compute single-quasiparticle excitations via tangent-space QEA, and verify
against exact diagonalization on the same MPO:

.. code-block:: python

   import numpy as np
   import cirten

   n_sites = 8
   sites = [cirten.Site.spin(0.5) for _ in range(n_sites)]

   builder = cirten.MPOBuilder(sites).add_bilinear(np.diag(-np.ones(n_sites - 1), k=1), "Z")
   for i in range(n_sites):
       builder.add_local(i, "X", coeff=-1.0)
   hamiltonian = builder.build()

   ground_state = cirten.dmrg(hamiltonian, max_bond_dim=32)
   excitations = cirten.tangent_excitations(hamiltonian, ground_state, n_excitations=4)
   exact = cirten.exact_diag(hamiltonian, n_states=5)

   print(f"E0 = {ground_state.energy:.10f}, std = {ground_state.std:.2e}")
   print("QEA gaps:", excitations.excitation_energies)
   print("ED  gaps:", exact.excitation_energies[1:])

Where to Go Next
----------------

- :doc:`quickstart` — Full worked example with observables, entanglement
  entropy, and a solver selection guide.
- :doc:`guides/cqed` & :doc:`guides/qec` — Modeling fluxonium/transmon arrays,
  resonant crosstalk manifolds, and 2D stabilizer codes.
- :doc:`benchmarks/index` — Verification scorecard across 11 superconducting
  circuit, many-body, and QEC literature suites. All benchmark scripts are
  shared in the repository's
  `benchmarks/ <https://github.com/Harrinive/cirten/tree/main/benchmarks>`_
  directory using only the public API, serving as verified end-to-end examples
  that researchers and AI coding agents can follow directly to avoid API or
  modeling mistakes.
- :doc:`api/core` & :doc:`api/solvers` — Complete API reference and
  :doc:`architecture` contracts.

Citation & License
------------------

``cirten`` is released under the BSD 3-Clause License on
`GitHub <https://github.com/Harrinive/cirten>`_. If you use ``cirten`` in
academic work, please cite it using the metadata in
`CITATION.cff <https://github.com/Harrinive/cirten/blob/main/CITATION.cff>`_.

.. toctree::
   :maxdepth: 2
   :caption: User Guides
   :hidden:

   quickstart
   guides/cqed
   guides/qec
   architecture

.. toctree::
   :maxdepth: 2
   :caption: Benchmarks & Validation
   :hidden:

   Overview <benchmarks/index>
   benchmarks/superconducting_circuits
   benchmarks/many_body
   benchmarks/qec

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   :hidden:

   api/core
   api/solvers
   api/analysis
   api/interop
