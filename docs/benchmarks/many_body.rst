Classic Many-Body Models
========================

Three reference condensed-matter benchmarks checking ``cirten``'s DMRG,
tangent-space QEA, entanglement entropy, and exact-diagonalization tools
against analytical and high-precision literature values.

.. list-table::
   :header-rows: 1
   :widths: 28 48 24

   * - Benchmark
     - Physics & primary solvers
     - System scale
   * - :doc:`Transverse-Field Ising & CFT <tfim_cft>`
     - Critical transverse-field Ising model vs. Jordan--Wigner exact solution and CFT central charge :math:`c = 1/2`
     - :math:`L \le 100` spins
   * - :doc:`Heisenberg, AKLT & Haldane <heisenberg_aklt_haldane>`
     - Spin-1/2 Bethe ansatz, exact :math:`\chi = 2` AKLT ground state, and spin-1 Haldane bulk energy & gap
     - :math:`L \le 96` spins
   * - :doc:`1D Bose-Hubbard Model <bose_hubbard>`
     - 1D Bose--Hubbard Mott-insulator lobe boundary vs. strong-coupling expansion and KWM (2000)
     - :math:`L \le 64, d = 5` bosons

See :doc:`index` for the complete solver guide and 10/10 verification scorecard.

.. toctree::
   :maxdepth: 1
   :hidden:

   Transverse-Field Ising & CFT <tfim_cft>
   Heisenberg, AKLT & Haldane <heisenberg_aklt_haldane>
   1D Bose-Hubbard Model <bose_hubbard>
