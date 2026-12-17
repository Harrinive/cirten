Superconducting Circuits
========================

Six literature benchmarks validating ``cirten`` on superconducting-circuit
Hamiltonians: Josephson-junction (JJ) array plasma modes and coherent quantum
phase slips (CQPS), fluxonium superinductor scaling and matrix elements, static
and tunable-coupler qubit-ladder crosstalk, resonant multi-target DMRG-X
manifolds, multi-site normal-mode cosine MPOs, and real-space waveguide QED with
collective Dicke superradiance.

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
     - Fluxonium superinductor scaling, CQPS rate over 5 decades, array dispersion, and :math:`N_J = 180` charge matrix elements
     - :math:`N_J = 40, 120, 180` (:math:`\dim \approx 9^{180}`)
   * - :doc:`Qubit-Ladder Crosstalk <lange2025_crosstalk>`
     - Static and tunable-coupler transmon & fluxonium ladders via DMRG-X and Walsh--Hadamard crosstalk
     - :math:`4\times 2` & 18-site ladders (:math:`\dim \approx 10^{15}`)
   * - :doc:`Resonant Transmon MTDMRG-X <gonzalez2025_mtdmrgx>`
     - Resonant transmon--coupler avoided crossings and simultaneous MTDMRG-X variance scaling
     - 11 sites (:math:`\dim \approx 10^6`)
   * - :doc:`Multi-Fluxonium Normal Modes <qilimanjaro2026_cosines>`
     - Multi-fluxonium normal-mode multi-site cosine MPOs via 1-site 3S / orthogonalized DMRG
     - 6 & 11 modes (:math:`\dim = 1.02\times 10^9`)
   * - :doc:`Real-Space Waveguide QED <goto2025_waveguide_qed>`
     - Discrete :math:`LC` transmission line Bogoliubov vacuum, photon wavepacket revival, and collective Dicke superradiance via DMRG + TDVP
     - :math:`N = 200, d = 13, N_q = 1\text{--}3`

See :doc:`index` for the complete solver guide and 11/11 verification scorecard.

.. toctree::
   :maxdepth: 1
   :hidden:

   JJ-Array Excitations & CQPS <rui2025_jj_array>
   Fluxonium Array Scaling <dipaolo2021_fluxonium_array>
   Qubit-Ladder Crosstalk <lange2025_crosstalk>
   Resonant Transmon MTDMRG-X <gonzalez2025_mtdmrgx>
   Multi-Fluxonium Normal Modes <qilimanjaro2026_cosines>
   Real-Space Waveguide QED <goto2025_waveguide_qed>
