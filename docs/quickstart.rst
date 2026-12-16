Quickstart
==========

Installation
------------

``cirten`` requires Python 3.11 or newer. Install the core package from PyPI:

.. code-block:: bash

   pip install cirten
   # Optional superconducting-circuit & QuTiP adapters:
   pip install "cirten[cqed]"
   # Optional pulse-control (dynamiqs) adapter, or all adapters:
   pip install "cirten[control]"
   pip install "cirten[all]"

Or with ``uv``:

.. code-block:: bash

   uv add cirten

For local development from a source checkout, run ``uv sync`` in the repository root.

1D Spin Chain: Ground State, Excitations, and Exact Oracle
----------------------------------------------------------

Build an 8-site transverse-field Ising chain, compute its ground state and
lowest excitations, cross-check against exact diagonalization, and measure
observables:

.. code-block:: python

   import numpy as np
   import cirten

   n_sites = 8
   sites = [cirten.Site.spin(0.5) for _ in range(n_sites)]

   # Transverse-field Ising model: H = -sum Z_i Z_{i+1} - g sum X_i
   zz_coupling = np.diag(-np.ones(n_sites - 1), k=1)
   builder = cirten.MPOBuilder(sites).add_bilinear(zz_coupling, "Z", label="zz")
   for site_idx in range(n_sites):
       builder.add_local(site_idx, "X", coeff=-1.0)
   hamiltonian = builder.build()

   # 1. Ground state via 1-site 3S subspace-expansion DMRG
   ground_state = cirten.dmrg(hamiltonian, max_bond_dim=32)
   print(f"E0 = {ground_state.energy:.10f}, std = {ground_state.std:.2e}")

   # 2. Single-quasiparticle excitations via Tangent-Space QEA
   excitations = cirten.tangent_excitations(hamiltonian, ground_state, n_excitations=4)
   print("QEA gaps:", excitations.excitation_energies)

   # 3. Matrix-free exact diagonalization oracle on the exact same MPO
   exact_spectrum = cirten.exact_diag(hamiltonian, n_states=5)
   print("ED gaps :", exact_spectrum.excitation_energies[1:])

   # 4. Observables and entanglement
   magnetization_z = cirten.expectation(ground_state, "Z")
   zz_correlator = cirten.correlator(ground_state, "Z", "Z", connected=True)
   mid_bond_entropy = cirten.entanglement_entropy(ground_state, bond=n_sites // 2 - 1)

Choosing the Right Solver
-------------------------

- **Ground state:** :func:`~cirten.dmrg` (``cirten.dmrg(hamiltonian, max_bond_dim=...)``;
  defaults to strictly single-site (3S) subspace expansion; pass ``two_site=True`` for
  2-site sweeps).
- **Low-lying eigenstates:** :func:`~cirten.dmrg` with ``n_states=K``
  (sequential orthogonalized DMRG; pass ``orthogonal_to=[ground_state]`` to reuse an
  existing ground state, or ``multitarget=True`` for simultaneous multi-target MPS).
- **Targeted interior eigenstates / resonant manifolds:** :func:`~cirten.dmrg` with
  ``targets=config`` (DMRG-X) or ``targets=[config_1, config_2, ...]`` (MTDMRG-X); see
  :doc:`guides/cqed`.
- **Collective modes above multi-excitation continua:**
  :func:`~cirten.tangent_excitations` (quasiparticle excitation ansatz, QEA, with optional
  ``probes=...``) or :class:`~cirten.TangentSpace`.
- **Small-system exact verification:** :func:`~cirten.exact_diag` acting directly on the
  same :class:`~cirten.MPO`.
- **Real-time dynamics & spectral densities:** :func:`~cirten.tdvp` and
  :func:`~cirten.spectral_function`.
