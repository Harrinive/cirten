Benchmark Overview
==================

Every solver and diagnostic in ``cirten`` is validated across **11 standalone benchmarks**
spanning superconducting-circuit arrays, multi-qubit couplers, real-space waveguide QED,
classic many-body spin and boson chains, and 1D/2D quantum error correction (QEC)
stabilizer codes. All benchmark scripts are shared in the repository's
`benchmarks/ <https://github.com/Harrinive/cirten/tree/main/benchmarks>`_ directory,
use only ``cirten``'s public top-level API, and save machine-readable certificates to
``benchmarks/results/*.json``. Beyond validation, these self-contained scripts serve as
verified end-to-end examples that both researchers and AI coding agents can follow
directly—reducing API, convention, and modeling mistakes when adapting ``cirten`` to new
circuits or many-body models.

Which Solver Fits Which Problem?
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 26 48

   * - Physical task
     - Primary ``cirten`` tool
     - Validated benchmarks
   * - Ground state & low-lying spectrum
     - :func:`~cirten.dmrg` (1-site strictly single-site subspace expansion (3S) / 2-site / orthogonalized / ``multitarget=True``)
     - | :doc:`Fluxonium Array Scaling <dipaolo2021_fluxonium_array>`
       | :doc:`Multi-Fluxonium Normal Modes <qilimanjaro2026_cosines>`
       | :doc:`Transverse-Field Ising & CFT <tfim_cft>`
       | :doc:`Heisenberg, AKLT & Haldane <heisenberg_aklt_haldane>`
       | :doc:`1D Bose-Hubbard Model <bose_hubbard>`
       | :doc:`Repetition & Cluster Codes <cluster_repetition>`
       | :doc:`Rotated Surface & Toric Codes <toric_surface>`
   * - Collective excitations & gaps above dense continua
     - :class:`~cirten.TangentSpace` / :func:`~cirten.tangent_excitations` (quasiparticle excitation ansatz, QEA)
     - | :doc:`JJ-Array Excitations & CQPS <rui2025_jj_array>`
       | :doc:`Transverse-Field Ising & CFT <tfim_cft>`
       | :doc:`Heisenberg, AKLT & Haldane <heisenberg_aklt_haldane>`
       | :doc:`Repetition & Cluster Codes <cluster_repetition>`
   * - Interior computational states & resonant gate manifolds
     - :func:`~cirten.dmrg` with ``targets=...`` (DMRG-X / MTDMRG-X)
     - | :doc:`JJ-Array Excitations & CQPS <rui2025_jj_array>`
       | :doc:`Qubit-Ladder Crosstalk <lange2025_crosstalk>`
       | :doc:`Resonant Transmon MTDMRG-X <gonzalez2025_mtdmrgx>`
   * - Time-domain dynamics & dynamical spectral functions
     - :func:`~cirten.tdvp`, :func:`~cirten.spectral_function`
     - | :doc:`Real-Space Waveguide QED <goto2025_waveguide_qed>`
       | :doc:`Transverse-Field Ising & CFT <tfim_cft>`
       | :doc:`Heisenberg, AKLT & Haldane <heisenberg_aklt_haldane>`
   * - Small-system exact cross-check on the same MPO
     - :func:`~cirten.exact_diag`
     - All 11 suites: machine precision (:math:`10^{-14}\text{--}10^{-17}`) on the spin, boson, stabilizer, waveguide-QED, and fluxonium/circuit-chain benchmarks, and :math:`\sim 10^{-10}` GHz on the complex multi-site cosine MPO benchmark

Verification Scorecard (11 / 11 Passed)
---------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 44 22 12

   * - Benchmark
     - Headline verified result
     - System scale
     - Status
   * - :doc:`JJ-Array Excitations & CQPS <rui2025_jj_array>`
     - Set 1 (:math:`N_J=80`) :math:`|\Delta E_{0k}|` matches Fig. 1(b) to :math:`3.3` kHz; Set 2 (:math:`N_J=43`) :math:`\chi_{\phi 2}(\Phi_{\mathrm{ext}})` matches Fig. 2(b) to :math:`\le 0.30` MHz; Set 3 (:math:`N_J=40`) CQPS :math:`\chi_{\phi 2}(z, n_g)` matches Fig. 3(a) to :math:`\le 0.43` MHz (:math:`z \le 0.13`)
     - :math:`N_J = 40, 43, 80` JJs
     - **PASS**
   * - :doc:`Fluxonium Array Scaling <dipaolo2021_fluxonium_array>`
     - Fig. 4(a) (:math:`N_J=40`) to :math:`\le 0.28` MHz; Fig. 3 CQPS over 5 decades to :math:`0.012\%\text{--}0.031\%`; Fig. 2(a) (:math:`N_J=120`) to :math:`0.04\text{--}2.50` MHz; Fig. 6 (:math:`N_J=180`) :func:`~cirten.transition_elements` & :math:`\cos/\sin\hat{\phi}` match all 26 ME to :math:`\le 0.00224` (:math:`\chi=32\to 48` diff :math:`\le 3.1\times 10^{-5}`)
     - :math:`N_J = 40, 120, 180` (:math:`\dim \approx 9^{180}`)
     - **PASS**
   * - :doc:`Qubit-Ladder Crosstalk <lange2025_crosstalk>`
     - Static :math:`4\times 2` (:math:`d=6`, 768 states) matches Fig. 2(a--b) to :math:`\le 0.03\%` / :math:`4.4\times 10^{-4}`; 18-site transmon coupler matches Figs. 3 & 4(a) to :math:`\le 0.06\%`; 18-site Table II fluxonium matches Figs. 7 & 8(a--b) to :math:`\le 0.11\%`
     - :math:`4\times 2` & 18-site ladders (:math:`\dim \approx 10^{15}`)
     - **PASS**
   * - :doc:`Resonant Transmon MTDMRG-X <gonzalez2025_mtdmrgx>`
     - 12-detuning 7-site ED err :math:`\le 2.1\times 10^{-14}` GHz; 11-site monotonic :math:`\mathrm{Var}(H)` (:math:`4.1\times 10^{-6} \to 1.6\times 10^{-11}\ \mathrm{GHz}^2`); :math:`d=1\to 2` shift suppression :math:`\sim 10^4\times` matching Fig. 6 scales
     - 11 sites (:math:`\dim \approx 10^6`)
     - **PASS**
   * - :doc:`Multi-Fluxonium Normal Modes <qilimanjaro2026_cosines>`
     - 6-mode :math:`m=14` matches Fig. 2(a) to :math:`\le 0.11` MHz (30 transitions; peak :math:`1.0761` vs. :math:`1.076` GHz); 11-mode exact Table VII matches all 7 transitions to :math:`\le 0.35\%` verbatim (:math:`\le 0.28` MHz with unrounded App. A rules; :math:`\chi=32\to 64` diff :math:`0.24` MHz)
     - 6 & 11 modes (:math:`\dim = 1.02\times 10^9`)
     - **PASS**
   * - :doc:`Real-Space Waveguide QED <goto2025_waveguide_qed>`
     - :math:`N=3` ED/``expm`` :math:`\le 1.6\times 10^{-13}`; Fig. 4 single-qubit matches to :math:`\le 0.0095` (:math:`\bar{\gamma}_1 = 1.355` vs. :math:`1.358\times 10^{-2}`, revival :math:`t_r = 31.7` vs. :math:`10\pi`); Fig. 6 Dicke superradiance (:math:`N_q = 1\text{--}3`) matches to :math:`\le 0.0035`, rescaled :math:`N_q = 3` is :math:`3.13`
     - :math:`N = 200, d = 13, N_q = 1\text{--}3`
     - **PASS**
   * - :doc:`Transverse-Field Ising & CFT <tfim_cft>`
     - Exact Jordan--Wigner match :math:`8.0\times 10^{-13}` (:math:`L = 100`), CFT :math:`c_\infty = 0.49998`, bulk correlators :math:`\le 2.3\times 10^{-10}`, and :math:`L = 32` TDVP :math:`S^{xx}(k, \omega)` err :math:`\le 1.1\times 10^{-8}` (0.0 peak err)
     - :math:`L \le 100` spins
     - **PASS**
   * - :doc:`Heisenberg, AKLT & Haldane <heisenberg_aklt_haldane>`
     - Spin-1/2 Bethe :math:`0.0064\%`; AKLT exact :math:`\chi=2` & correlators :math:`2.6\times 10^{-12}`; Haldane bulk :math:`6.7\times 10^{-10}`, QEA gap :math:`0.85\%`, :math:`\xi = 6.19`, and White--Affleck TDVP :math:`S^{zz}(k, \omega)` :math:`0.018\%\text{--}1.86\%`
     - :math:`L \le 96` spins
     - **PASS**
   * - :doc:`1D Bose-Hubbard Model <bose_hubbard>`
     - ED :math:`\le 4.0\times 10^{-15}`; :math:`L \in \{24, 48, 64\}` (:math:`\max\sigma_E = 8.4\times 10^{-5}`) matches 3rd-order FM to :math:`0.0066\%` and KWM (2000) reentrant Mott lobe to :math:`\le 0.0031\,U`
     - :math:`L \le 64, d = 5` bosons
     - **PASS**
   * - :doc:`Repetition & Cluster Codes <cluster_repetition>`
     - 2- & 4-fold stabilizer degeneracies :math:`1.2\times 10^{-14}`, exact :math:`S=\ln 2`, string order :math:`1.0`, perturbed QEA gap :math:`8.0\times 10^{-15}`
     - :math:`L \le 20` qubits
     - **PASS**
   * - :doc:`Rotated Surface & Toric Codes <toric_surface>`
     - :math:`d=3` surface code vs. ED :math:`\le 1.4\times 10^{-14}`; stabilizer cylinder :math:`\gamma = \ln 2` to :math:`3.0\times 10^{-15}`
     - 9--28 qubits (2D / cylinder)
     - **PASS**

Benchmark Categories
--------------------

The 11 suites are organized into three categories in the sidebar:

- :doc:`superconducting_circuits` — Six superconducting-circuit benchmarks
  covering Josephson-junction array excitations and coherent quantum phase
  slips (CQPS), fluxonium superinductor scaling and matrix elements,
  transmon/fluxonium ladder crosstalk, resonant multi-target DMRG-X,
  multi-fluxonium normal-mode cosines, and real-space waveguide QED with
  Dicke superradiance.
- :doc:`many_body` — Three classic spin and boson benchmarks covering the
  critical transverse-field Ising model (CFT central charge), Heisenberg /
  AKLT / Haldane chains, and the 1D Bose--Hubbard Mott transition.
- :doc:`qec` — Two stabilizer-code benchmarks covering 1D repetition and
  cluster-state codes, 2D rotated surface codes, and toric-code cylinders.
