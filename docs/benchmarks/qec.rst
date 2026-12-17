Quantum Error Correction Codes
==============================

Two stabilizer-code benchmarks validating multi-site Pauli-string MPOs,
bandwidth-minimizing 2D site ordering, ground-space degeneracies, string order,
and topological entanglement entropy.

.. list-table::
   :header-rows: 1
   :widths: 28 48 24

   * - Benchmark
     - Physics & primary solvers
     - System scale
   * - :doc:`Repetition & Cluster Codes <cluster_repetition>`
     - 1D repetition and cluster-state SPT stabilizer degeneracies, string order, and perturbed QEA gap
     - :math:`L \le 20` qubits
   * - :doc:`Rotated Surface & Toric Codes <toric_surface>`
     - :math:`d=3` rotated surface code vs. ED and toric-code cylinder topological entanglement entropy :math:`\gamma = \ln 2`
     - 9--28 qubits (2D / cylinder)

See :doc:`index` for the complete solver guide and 11/11 verification scorecard.

.. toctree::
   :maxdepth: 1
   :hidden:

   Repetition & Cluster Codes <cluster_repetition>
   Rotated Surface & Toric Codes <toric_surface>
