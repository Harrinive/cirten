Superconducting Circuits & cQED Guide
=====================================

Building Circuit Hamiltonians
-----------------------------

``cirten`` supports three complementary paths for superconducting circuits:

1. **Direct scqubits bridge:** :func:`~cirten.interop.from_scqubits` converts
   single ``QuantumSystem`` objects (``Fluxonium``, ``Transmon``, ``Oscillator``,
   ``Circuit``) into :class:`~cirten.Site` objects in their truncated eigenbasis and
   converts composite ``scqubits.HilbertSpace`` instances directly into an
   :class:`~cirten.MPO` matching ``HilbertSpace.hamiltonian()`` to machine precision.
2. **Dense capacitive/inductive networks via SVD-compressed bilinears:**
   :meth:`~cirten.MPOBuilder.add_bilinear` factorizes arbitrary dense coupling matrices
   :math:`M_{ij}` (such as inverse capacitance matrices :math:`C^{-1}` or mutual
   inductances) into minimal-bond-dimension MPOs with both relative and absolute
   roundoff floors so :math:`10^{-15}` noise never spawns spurious bond channels.
3. **Full nonlinear Josephson cosines across multiple modes:**
   :meth:`~cirten.MPOBuilder.add_string` encodes exact multi-site exponential products

   .. math::

      -E_J \cos\!\Bigl(\sum_\mu \alpha_\mu \hat{\phi}_\mu + \theta\Bigr)
      = -\frac{E_J}{2} e^{i\theta} \prod_\mu e^{i\alpha_\mu \hat{\phi}_\mu} + \mathrm{h.c.},

   where :math:`E_J` is the Josephson energy, :math:`\alpha_\mu` is the participation of
   mode phase :math:`\hat{\phi}_\mu` across the junction, and :math:`\theta` is the external
   flux bias; :meth:`~cirten.MPOBuilder.add_cell_mpo` embeds intra-cell nonlinear blocks
   without increasing inter-cell MPO bond dimension.

Building a Coupled Fluxonium Lattice
------------------------------------

The snippet below builds a :math:`2\times 2` capacitively coupled fluxonium lattice using
``scqubits`` and :class:`~cirten.MPOBuilder`, producing a compressed :class:`~cirten.MPO`
``H`` (in GHz) ready for the crosstalk calculation that follows:

.. code-block:: python

   import numpy as np
   import scqubits as scq
   import cirten
   from cirten.interop import from_scqubits

   # 1. Construct four detuned half-flux fluxonium qubits in their truncated eigenbases
   ej_values = [4.0, 4.3, 4.6, 4.9]
   qubits = [
       scq.Fluxonium(EJ=ej, EC=1.0, EL=0.5, flux=0.5, cutoff=40, truncated_dim=6)
       for ej in ej_values
   ]
   sites = [from_scqubits(q) for q in qubits]

   # 2. Define 2x2 nearest-neighbor lattice coupling and order sites onto a 1D chain
   adjacency = np.array(
       [
           [0, 1, 1, 0],
           [1, 0, 0, 1],
           [1, 0, 0, 1],
           [0, 1, 1, 0],
       ],
       dtype=float,
   )
   order = cirten.order_sites(adjacency, method="rcm")
   sites = [sites[idx] for idx in order]
   coupling_ghz = 0.02 * adjacency[np.ix_(order, order)]

   # 3. Assemble the lattice Hamiltonian MPO
   builder = cirten.MPOBuilder(sites)
   builder.add_local_energies(shift_ground=True)
   builder.add_bilinear(np.triu(coupling_ghz, k=1), "n", label="cap")
   H = builder.build()

Resonant Manifolds & Crosstalk Analysis
---------------------------------------

Continuing with ``H`` from above, use multi-target excited-state DMRG (MTDMRG-X) to
resolve a 4-state computational manifold on the first two qubits directly, match dressed
eigenstates one-to-one against bare product states via the Hungarian assignment
algorithm, and extract all-order :math:`Z`-basis crosstalk weights via the Fast
Walsh--Hadamard Transform:

.. code-block:: python

   cfgs = [(0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (1, 1, 0, 0)]
   spec = cirten.dmrg(H, targets=cfgs, max_bond_dim=32)
   matched = cirten.match_bare_states(spec, cfgs, min_overlap=0.9)
   e_map = {
       cfgs[int(c)][:2]: float(spec.energies[int(s)])
       for s, c in zip(matched["state_indices"], matched["config_indices"])
   }
   paulis = cirten.effective_pauli_hamiltonian(e_map, max_weight=2)
   zeta_zz = 4.0 * paulis["ZZ"]

Downstream Control & Sweeps
---------------------------

- :func:`~cirten.interop.to_dynamiqs` projects a low-energy eigenstate manifold and
  drive operators into ``dynamiqs.QArray`` (with explicit ``GHz`` to :math:`2\pi` rad/ns
  conversion) for pulse-level optimal control.
- :func:`~cirten.interop.as_model_backend` wraps a static or bias-dependent ``cirten``
  solver in a stateful parameter-sweep interface (``apply_bias``, ``eigenvals``,
  ``eigensys``, ``spectrum``, ``copy``) with automatic spectrum caching.
- :func:`~cirten.interop.to_qutip` and :func:`~cirten.interop.from_qutip` provide
  QuTiP 5-safe conversions preserving composite ``dims``.
