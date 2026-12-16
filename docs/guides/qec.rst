2D Lattices & QEC Stabilizer Codes
==================================

Bandwidth-Minimizing 1D Ordering
--------------------------------

To simulate 2D qubit grids, circuit graphs, or QEC Tanner graphs with 1D MPS/MPOs,
map the interaction graph to a low-bandwidth 1D chain using :func:`~cirten.order_sites`
(supporting ``'snake'``, Reverse Cuthill--McKee ``'rcm'``, and Fiedler ``'spectral'``):

.. code-block:: python

   import numpy as np
   import cirten

   # Nearest-neighbor adjacency for a 3x3 rotated surface-code patch (9 data qubits)
   edges = [(0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8),
            (0, 3), (3, 6), (1, 4), (4, 7), (2, 5), (5, 8)]
   adjacency = np.zeros((9, 9), dtype=float)
   for i, j in edges:
       adjacency[i, j] = adjacency[j, i] = 1.0

   perm = cirten.order_sites(adjacency, method="rcm")

Multi-Body Stabilizer MPOs & Degenerate Ground Manifolds
--------------------------------------------------------

Arbitrary-weight Pauli stabilizers (such as 3-body cluster terms :math:`Z_{i-1} X_i Z_{i+1}`
or 4-body surface/toric-code terms :math:`X_a X_b X_c X_d` and :math:`Z_a Z_b Z_c Z_d`)
are assembled directly with :meth:`~cirten.MPOBuilder.add_string` and compressed with
``build(compress=True)``. For example, the :math:`d=3` rotated surface code (2-fold
degenerate planar logical manifold; a closed torus has 4-fold degeneracy):

.. code-block:: python

   inv_perm = {orig: pos for pos, orig in enumerate(perm)}
   x_stabilizers = [(0, 1, 3, 4), (4, 5, 7, 8), (1, 2), (6, 7)]
   z_stabilizers = [(1, 2, 4, 5), (3, 4, 6, 7), (0, 3), (5, 8)]

   sites = [cirten.Site.spin(0.5) for _ in range(9)]
   builder = cirten.MPOBuilder(sites)
   for support in x_stabilizers:
       builder.add_string([(inv_perm[q], "X") for q in support], coeff=-1.0)
   for support in z_stabilizers:
       builder.add_string([(inv_perm[q], "Z") for q in support], coeff=-1.0)
   H_code = builder.build(compress=True)

   # Resolve the 2-fold degenerate logical ground manifold simultaneously via MTDMRG
   spec = cirten.dmrg(H_code, n_states=2, multitarget=True, max_bond_dim=32)
   entropies = cirten.entanglement_entropy(spec.states[0])
