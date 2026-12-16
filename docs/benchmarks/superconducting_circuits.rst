Superconducting Circuits
========================

Five literature benchmarks validating ``cirten`` on superconducting-circuit
Hamiltonians: Josephson-junction (JJ) array plasma modes and coherent quantum
phase slips (CQPS), fluxonium superinductor scaling, static and tunable-coupler
qubit-ladder crosstalk, resonant multi-target DMRG-X manifolds, and multi-site
normal-mode cosine MPOs.

.. list-table::
   :header-rows: 1
   :widths: 28 48 24

   * - Benchmark
     - Physics & primary solvers
     - System scale
   * - :doc:`JJ-Array Excitations & CQPS <rui2025_jj_array>`
     - JJ-array excitations, dispersive shifts, and CQPS via 1-site 3S DMRG, QEA, and DMRG-X
     - :math:`N_J = 40, 43, 80` JJs
   * - :doc:`Fluxonium Array Scaling <dipaolo2021_fluxonium_array>`
     - Fluxonium superinductor scaling, CQPS rate over 5 decades, and array dispersion
     - :math:`N_J = 40, 120` (:math:`\dim \approx 3.2\times 10^{114}`)
   * - :doc:`Qubit-Ladder Crosstalk <lange2025_crosstalk>`
     - Static and tunable-coupler transmon & fluxonium ladders via DMRG-X and Walsh--Hadamard crosstalk
     - :math:`4\times 2` & 18-site ladders (:math:`\dim \approx 10^{15}`)
   * - :doc:`Resonant Transmon MTDMRG-X <gonzalez2025_mtdmrgx>`
     - Resonant transmon--coupler avoided crossings and simultaneous MTDMRG-X variance scaling
     - 11 sites (:math:`\dim \approx 10^6`)
   * - :doc:`Multi-Fluxonium Normal Modes <qilimanjaro2026_cosines>`
     - Multi-fluxonium normal-mode multi-site cosine MPOs via 1-site 3S / orthogonalized DMRG
     - 6 & 11 modes (:math:`\dim = 1.02\times 10^9`)

See :doc:`index` for the complete solver guide and 10/10 verification scorecard.

.. toctree::
   :maxdepth: 1
   :hidden:

   JJ-Array Excitations & CQPS <rui2025_jj_array>
   Fluxonium Array Scaling <dipaolo2021_fluxonium_array>
   Qubit-Ladder Crosstalk <lange2025_crosstalk>
   Resonant Transmon MTDMRG-X <gonzalez2025_mtdmrgx>
   Multi-Fluxonium Normal Modes <qilimanjaro2026_cosines>
