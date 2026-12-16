1D Bose-Hubbard Model: Mott Lobe and Superfluid Transition
==========================================================

Motivation
----------

Superconducting-circuit lattices (coupled transmons and Josephson-junction arrays) require
multi-level bosonic sites (:math:`d > 2`) and fixed excitation-number sectors without
block-sparse :math:`U(1)` tensors. At unit filling (:math:`\bar{n} = 1`), the 1D
Bose-Hubbard chain undergoes a Berezinskii--Kosterlitz--Thouless (BKT) transition at
:math:`(J/U)_c = 0.297 \pm 0.01` from a gapped Mott insulator with a characteristic
reentrant lower chemical-potential boundary to a gapless Luttinger-liquid superfluid.
This suite validates ``cirten``'s density matrix renormalization group (DMRG) solver on
multi-level sites (:math:`d = 4, 5, 6`) against exact diagonalization (ED), exact
3rd-order thermodynamic strong-coupling perturbation theory (Freericks and Monien, 1996),
and published thermodynamic DMRG Mott-lobe boundaries (Kühner and Monien, 1998; Kühner,
White, and Monien, 2000).

System and Hamiltonian
----------------------

On an open 1D chain of :math:`L` bosonic sites truncated to local Fock dimension :math:`d`
(:math:`n_i \in \{0, \dots, d - 1\}`, :math:`U = 1.0`),

.. math::

   H = -J \sum_{i=1}^{L-1} \bigl(a_i^\dagger a_{i+1} + a_{i+1}^\dagger a_i\bigr) + \frac{U}{2} \sum_{i=1}^{L} n_i (n_i - 1) - \mu \sum_{i=1}^{L} n_i.

Canonical particle-number sectors :math:`N_{\mathrm{target}} \in \{L - 1, L, L + 1\}` are
isolated via a centered quadratic number penalty with
:math:`\delta n_i = n_i - (N_{\mathrm{target}} / L) I` and a sector-centered chemical
potential shift :math:`\mu_{\mathrm{ref}}`:

.. math::

   H_{\mathrm{pen}}(N_{\mathrm{target}}) = H(\mu_{\mathrm{ref}}) + \lambda (\hat{N} - N_{\mathrm{target}})^2
   = H(\mu_{\mathrm{ref}}) + \lambda \sum_{i=1}^{L} \delta n_i^2 + 2\lambda \sum_{i < j} \delta n_i \delta n_j.

Centering :math:`\delta n_i` eliminates the :math:`O(\lambda N_{\mathrm{target}}^2)`
scalar offset cancellation and keeps all local matrix product operator (MPO) entries
:math:`O(1)` at large :math:`L`. Because :math:`[\hat{N}, H] = 0`, the shift
:math:`-\mu_{\mathrm{ref}} \hat{N}` is an exact operator identity cancelled when
recovering the bare canonical energy :math:`E_0(N) = \langle H(\mu = 0) \rangle`, while
placing :math:`N_{\mathrm{target}}` near the grand-canonical minimum so a gentle,
well-conditioned penalty :math:`\lambda \in [0.05, 0.15]` cleanly separates neighboring
sectors without inflating the local effective-Hamiltonian stiffness. At unit filling
(:math:`N = L`), the particle and hole chemical potentials and Mott gap are

.. math::

   \mu_+(L) = E_0(L + 1) - E_0(L), \qquad
   \mu_-(L) = E_0(L) - E_0(L - 1), \qquad
   \Delta_M(L) = \mu_+(L) - \mu_-(L).

We test (i) an :math:`L = 5, d = 4` exact ED comparison across Mott and superfluid
couplings, (ii) a local Fock-cutoff check (:math:`d = 5` vs. :math:`d = 6`) at
:math:`L = 24, J/U = 0.35`, and (iii) a multi-size unit-filling Mott-lobe scan across
:math:`L \in \{24, 48, 64\}` (:math:`d = 5`, :math:`\dim \le 5^{64}`) and
:math:`J/U \in \{0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35\}` extrapolated to
:math:`L \to \infty`.

Method
------

- **Built-in cirten capabilities:** Multi-level bosonic sites use :meth:`~cirten.Site.boson`,
  and the MPO is assembled via :class:`~cirten.MPOBuilder`
  (:meth:`~cirten.MPOBuilder.add_local` and :meth:`~cirten.MPOBuilder.add_bilinear`, which
  compresses the all-to-all centered penalty :math:`2\lambda \sum_{i<j} \delta n_i \delta n_j`
  into an exact rank-1 MPO channel independent of :math:`L`). All ground states use
  :func:`~cirten.dmrg` with 1-site strictly single-site subspace expansion (3S;
  ``two_site=False, mixer=True``), seeded from exact-sector states via
  :meth:`~cirten.MPS.from_product` (:math:`\Delta N = 0`) or public :class:`~cirten.MPS`
  constructors (:math:`\Delta N = \pm 1`). Matrix-free :func:`~cirten.exact_diag` validates
  the identical MPO at :math:`L = 5`, :func:`~cirten.expectation` checks particle-number
  conservation, :meth:`~cirten.MPO.expectation` and :meth:`~cirten.MPO.variance` cross-check
  the bare Hamiltonian energy and residual, and every :class:`~cirten.StateResult` certifies
  the exact energy standard deviation
  :math:`\sigma_E = \sqrt{\langle H^2 \rangle - \langle H \rangle^2}`.
- **Benchmark-side setup:** For :math:`\Delta N = \pm 1`, each solve is seeded with an
  exact-sector bond-dimension-2 standing-wave MPS
  :math:`\sum_j \sqrt{2/(L+1)} \sin(\pi (j+1)/(L+1))\, |1 \cdots s_j \cdots 1\rangle`
  (:math:`s_j \in \{0, 2\}`), eliminating slow diffusive sweeps of a localized defect across
  open chains. First-principles :math:`\mu_{\mathrm{ref}}` shifts from the 3rd-order
  strong-coupling estimate pair with :math:`\lambda = \mathrm{clip}(0.8 J/U, 0.05, 0.15)`
  and a tailored ``max_bond_dim`` schedule (:math:`\chi \in [32, 216]`) to keep
  :math:`\sigma_E < 10^{-4}` across all 63 canonical sectors. Thermodynamic limits
  :math:`\mu_\pm(\infty)` and :math:`\Delta_M(\infty)` are extracted via a three-size
  quadratic fit in :math:`1/L` (:math:`c_0 + c_1/L + c_2/L^2` over
  :math:`L \in \{24, 48, 64\}`), bridging the gapped Mott :math:`O(1/L^2)` standing-wave
  scaling and the gapless Luttinger-liquid :math:`O(1/L)` scaling, alongside two-point
  :math:`1/L` and :math:`1/L^2` fits on :math:`(48, 64)`. Results are compared directly
  against the exact thermodynamic 3rd-order 1D Freericks--Monien expansion
  (:math:`x = J/U`, Eqs. (11)--(12) of Freericks and Monien, 1996, with no finite-size
  heuristic),

  .. math::

     \frac{\mu_+^{(3)}}{U} = 1 - 4x + x^2 + 6x^3, \qquad
     \frac{\mu_-^{(3)}}{U} = 2x - 4x^2, \qquad
     \frac{\Delta_M^{(3)}}{U} = 1 - 6x + 5x^2 + 6x^3,

  and against published thermodynamic DMRG Mott-lobe boundaries extracted from vector-PDF
  Figs. 9 and 10 of Kühner, White, and Monien (2000).

Results and Verification
------------------------

All checks pass in ``2223.86 s`` across 10 single-threaded workers on ``x86_64`` Linux.
At :math:`L = 5, d = 4` (:math:`\mu = 0.4`), :func:`~cirten.dmrg` matches
:func:`~cirten.exact_diag` to machine precision with exact total boson number:

- **Mott** (:math:`J/U = 0.1`): :math:`E_0^{\mathrm{DMRG}} = -2.157127083617099` vs.
  :math:`E_0^{\mathrm{ED}} = -2.157127083617095` (err :math:`4.0\times 10^{-15}`,
  :math:`\sigma_E = 0.0`, :math:`\langle \hat{N} \rangle = 5.000000000000001`).
- **Superfluid** (:math:`J/U = 0.5`): :math:`E_0^{\mathrm{DMRG}} = -5.169109598372669` vs.
  :math:`E_0^{\mathrm{ED}} = -5.169109598372666` (err :math:`3.6\times 10^{-15}`,
  :math:`\sigma_E = 1.33\times 10^{-7}`, :math:`\langle \hat{N} \rangle = 6.999999999999998`).

Across all 63 multi-size canonical sectors (:math:`L \in \{24, 48, 64\}`,
:math:`N \in \{L - 1, L, L + 1\}`), every solve converges on the first pass with maximum
particle-number drift :math:`1.12\times 10^{-11}` and global maximum energy uncertainty
:math:`\max \sigma_E = 8.36\times 10^{-5}` (:math:`\max \sigma_{E,\mathrm{bare}} = 8.36\times 10^{-5}`).
At :math:`J/U = 0.05`, centering the penalty, shifting :math:`\mu_{\mathrm{ref}}`, and
seeding the delocalized standing wave tighten :math:`\max \sigma_E` from
:math:`4.69\times 10^{-3}` down to :math:`1.37\times 10^{-6}` at :math:`L = 24` and
:math:`1.26\times 10^{-6}` at :math:`L = 64`. At :math:`L = 24, J/U = 0.35`
(``max_bond_dim = 128``), increasing the local Fock cutoff from :math:`d = 5`
(:math:`n_{\max} = 4`) to :math:`d = 6` (:math:`n_{\max} = 5`) shifts the Mott gap by
only :math:`5.18\times 10^{-5}\,U` (:math:`0.042349` vs. :math:`0.042297`), certifying
Fock-truncation convergence even in the superfluid phase.

The three-size thermodynamic extrapolations (:math:`c_0 + c_1/L + c_2/L^2`) agree
quantitatively with both strong-coupling perturbation theory and published DMRG data
across the entire :math:`n_0 = 1` Mott lobe:

- **Strong-coupling limit:** At :math:`J/U = 0.05`, the extrapolated gap
  :math:`\Delta_M(\infty)/U = 0.71330` matches the exact 3rd-order Freericks--Monien value
  :math:`0.71325` to :math:`0.0066\%` (absolute difference :math:`4.7\times 10^{-5}\,U`)
  and Kühner--White--Monien (2000) :math:`0.71309` to :math:`2.1\times 10^{-4}\,U`. At
  :math:`J/U = 0.10`, :math:`\Delta_M(\infty)/U = 0.45787` matches Kühner--White--Monien
  :math:`0.45772` to :math:`1.5\times 10^{-4}\,U` (and differs from 3rd-order FM
  :math:`0.45600` by :math:`0.41\%`, consistent with the :math:`O((J/U)^4)` contribution);
  on the finite open chain :math:`L = 64`, :math:`\mu_+(64) = 0.61692` directly reproduces
  Kühner--White--Monien Fig. 3(b) (:math:`0.61690`).
- **Reentrant Mott lobe and BKT closure:** Across :math:`J/U \in [0.05, 0.25]`, the
  extrapolated boundaries :math:`\mu_-(\infty)` and :math:`\mu_+(\infty)` track
  Kühner--White--Monien (2000) within :math:`\le 0.0016\,U` (maximum gap discrepancy
  :math:`0.0031\,U` at :math:`J/U = 0.25`, where the correlation length approaches
  :math:`L = 64` and Elstner--Monien's 12th-order Padé gives :math:`0.01130\,U`), clearly
  reproducing the reentrant peak and downward bend of :math:`\mu_-(J/U)` from
  :math:`0.20835` at :math:`J/U = 0.20` to :math:`0.16935` at :math:`J/U = 0.25` and
  :math:`0.09364` at :math:`J/U = 0.30`. Approaching and crossing the 1D BKT transition
  :math:`(J/U)_c = 0.297 \pm 0.01`, the extrapolated gap closes smoothly to
  :math:`8\times 10^{-5}\,U` at :math:`J/U = 0.30` and :math:`-1.3\times 10^{-4}\,U`
  (linear :math:`1/L` residual :math:`2.8\times 10^{-4}\,U`) in the gapless superfluid at
  :math:`J/U = 0.35`, where :math:`L \Delta_M(L) \approx 1.00\,U` reflects textbook
  :math:`1/L` Luttinger-liquid sound-mode scaling.

.. figure:: _figures/bose_hubbard_results.svg
   :width: 88%
   :align: center

   Unit-filling (:math:`\bar{n} = 1`) 1D Bose-Hubbard Mott gap :math:`\Delta_M / U` and
   Mott-lobe chemical-potential boundaries :math:`\mu_\pm / U` from ``cirten`` 1-site 3S
   DMRG (:math:`L \in \{24, 48, 64\}, d = 5`, :math:`\max \sigma_E = 8.36\times 10^{-5}`),
   extrapolated to :math:`L \to \infty` and compared against the exact 3rd-order
   thermodynamic Freericks--Monien expansion and published thermodynamic DMRG Mott-lobe
   boundaries of Kühner, White, and Monien (PRB 61, 12474, 2000).

.. list-table:: Multi-size (:math:`L \in \{24, 48, 64\}, d = 5`) and extrapolated thermodynamic Mott gap :math:`\Delta_M / U` from ``bench_3c_bose_hubbard.json`` compared against 3rd-order Freericks--Monien (FM3) and published Kühner--White--Monien (KWM 2000) DMRG data. :math:`\max \sigma_E` is the largest energy standard deviation across all 9 solves (:math:`L \in \{24, 48, 64\}, N \in \{L - 1, L, L + 1\}`) at each :math:`J/U`.
   :header-rows: 1
   :widths: 9 11 11 11 13 13 11 10 11

   * - :math:`J/U`
     - :math:`L = 24`
     - :math:`L = 48`
     - :math:`L = 64`
     - Extrap. (:math:`L \to \infty`)
     - KWM 2000 (DMRG)
     - FM3 (3rd)
     - :math:`|\Delta_{\mathrm{KWM}}|`
     - :math:`\max \sigma_E`
   * - 0.05
     - 0.71648
     - 0.71419
     - 0.71384
     - 0.71330
     - 0.71309
     - 0.71325
     - 0.00021
     - :math:`1.37\times 10^{-6}`
   * - 0.10
     - 0.46705
     - 0.46066
     - 0.45962
     - 0.45787
     - 0.45772
     - 0.45600
     - 0.00015
     - :math:`2.17\times 10^{-5}`
   * - 0.15
     - 0.26551
     - 0.25134
     - 0.24881
     - 0.24365
     - 0.24287
     - 0.23275
     - 0.00078
     - :math:`1.79\times 10^{-5}`
   * - 0.20
     - 0.13157
     - 0.10586
     - 0.10016
     - 0.08482
     - 0.08661
     - 0.04800
     - 0.00179
     - :math:`4.76\times 10^{-5}`
   * - 0.25
     - 0.06993
     - 0.04083
     - 0.03322
     - 0.00956
     - 0.01265
     - -0.09375
     - 0.00309
     - :math:`8.36\times 10^{-5}`
   * - 0.30
     - 0.04927
     - 0.02478
     - 0.01863
     - 0.00008
     - 0.00164
     - -0.18800
     - 0.00156
     - :math:`7.16\times 10^{-5}`
   * - 0.35
     - 0.04235
     - 0.02091
     - 0.01561
     - -0.00013
     - ---
     - -0.23025
     - ---
     - :math:`6.21\times 10^{-5}`

.. list-table:: Extrapolated thermodynamic Mott-lobe chemical-potential boundaries :math:`\mu_- / U` and :math:`\mu_+ / U` (quadratic :math:`1/L` fit across :math:`L \in \{24, 48, 64\}`) compared against Kühner--White--Monien (2000) Figs. 9 and 10 and 3rd-order Freericks--Monien (FM3).
   :header-rows: 1
   :widths: 10 15 15 15 15 15 15

   * - :math:`J/U`
     - :math:`\mu_-` (``cirten``)
     - :math:`\mu_-` (KWM 2000)
     - :math:`\mu_-` (FM3)
     - :math:`\mu_+` (``cirten``)
     - :math:`\mu_+` (KWM 2000)
     - :math:`\mu_+` (FM3)
   * - 0.05
     - 0.08990
     - 0.08988
     - 0.09000
     - 0.80320
     - 0.80297
     - 0.80325
   * - 0.10
     - 0.15806
     - 0.15775
     - 0.16000
     - 0.61593
     - 0.61547
     - 0.61600
   * - 0.15
     - 0.19997
     - 0.20000
     - 0.21000
     - 0.44362
     - 0.44287
     - 0.44275
   * - 0.20
     - 0.20835
     - 0.20699
     - 0.24000
     - 0.29317
     - 0.29360
     - 0.28800
   * - 0.25
     - 0.16935
     - 0.16771
     - 0.25000
     - 0.17891
     - 0.18036
     - 0.15625
   * - 0.30
     - 0.09364
     - 0.09271
     - 0.24000
     - 0.09372
     - 0.09435
     - 0.05200
   * - 0.35
     - 0.01006
     - ---
     - 0.21000
     - 0.00993
     - ---
     - -0.02025

.. raw:: html

   <details class="cirten-params">
   <summary>Model and solver parameters (Appendix)</summary>

.. list-table:: Model, penalty, bond-dimension schedule, and solver settings used in ``bench_3c_bose_hubbard.py``
   :header-rows: 1
   :widths: 28 72

   * - Category
     - Setting
   * - Small-chain ED validation
     - :math:`L = 5, d = 4` (:math:`\dim = 1024`), :math:`U = 1.0`, :math:`\mu = 0.4`, :math:`\lambda = 0`, :math:`J/U \in \{0.1, 0.5\}`; :func:`~cirten.exact_diag` (``n_states=3``); :func:`~cirten.dmrg` (1-site 3S, ``max_bond_dim=32``, ``tol_energy=1e-12``)
   * - Fock-cutoff check
     - :math:`L = 24, J/U = 0.35`, ``max_bond_dim=128``, :math:`d = 5` vs. :math:`d = 6` across :math:`N \in \{23, 24, 25\}` (:math:`|\Delta_M(d=5) - \Delta_M(d=6)| = 5.18\times 10^{-5}`, :math:`\max \sigma_E(d=6) = 1.99\times 10^{-5}`)
   * - Multi-size Mott-lobe scan
     - :math:`L \in \{24, 48, 64\}`, :math:`d = 5` (:math:`n_{\max} = 4`), :math:`U = 1.0`, :math:`J/U \in \{0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35\}`, sectors :math:`N_{\mathrm{target}} \in \{L - 1, L, L + 1\}` (63 sectors total)
   * - Centered penalty & shift
     - Centered rank-1 bilinear :math:`\lambda (\sum_i \delta n_i)^2` with :math:`\lambda = \mathrm{clip}(0.8\,J/U, 0.05, 0.15)` and first-principles 3rd-order strong-coupling :math:`\mu_{\mathrm{ref}}` per sector; bare energies cross-checked via :meth:`~cirten.MPO.expectation` and :meth:`~cirten.MPO.variance`
   * - Bond-dimension schedule
     - ``max_bond_dim`` per :math:`J/U = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35)`: :math:`(32, 48, 64, 80, 96, 112, 128)` at :math:`L = 24`; :math:`(32, 56, 80, 112, 144, 160, 176)` at :math:`L = 48`; :math:`(32, 56, 96, 128, 160, 192, 216)` at :math:`L = 64`
   * - 1-site 3S DMRG & seeding
     - :func:`~cirten.dmrg` (``two_site=False``, ``mixer=True``, ``svd_min=1e-12``, ``max_sweeps=35``, ``tol_energy=1e-11``, ``tol_entropy=1e-7``); :math:`\Delta N = 0` seeded from ``[1]*L``; :math:`\Delta N = \pm 1` seeded from exact :math:`\chi = 2` open-chain standing-wave MPS
   * - Extrapolation & provenance
     - Primary thermodynamic estimate: quadratic :math:`1/L` fit (:math:`c_0 + c_1/L + c_2/L^2`) across :math:`L \in \{24, 48, 64\}` (JSON also records two-point :math:`1/L` and :math:`1/L^2` fits on :math:`L = 48, 64`). Published KWM 2000 values extracted from vector-PDF Figs. 9 and 10 of ``cond-mat/9906019`` via ``pdftocairo -svg`` + XML path parsing and PNG overlay verification
   * - Sector conservation & runtime
     - Max sector drift :math:`1.12\times 10^{-11}` (guard :math:`< 10^{-4}`); max sweeps 27; wall time ``2223.86 s`` across 10 workers (``OMP_NUM_THREADS=1``) on ``x86_64`` Linux

.. raw:: html

   </details>

References
----------

- J\. K. Freericks and H. Monien, *Strong-coupling expansions for the pure and disordered Bose-Hubbard model*, Phys. Rev. B **53**, 2691 (1996) [arXiv:cond-mat/9508101].
- T\. D. Kühner and H. Monien, *Phases of the one-dimensional Bose-Hubbard model*, Phys. Rev. B **58**, R14741 (1998) [arXiv:cond-mat/9712307].
- N\. Elstner and H. Monien, *Dynamics and thermodynamics of the Bose-Hubbard model*, Phys. Rev. B **59**, 12184 (1999) [arXiv:cond-mat/9807033].
- T\. D. Kühner, S. R. White, and H. Monien, *One-dimensional Bose-Hubbard model with nearest-neighbor interaction*, Phys. Rev. B **61**, 12474 (2000) [arXiv:cond-mat/9906019].
- Benchmark script: ``benchmarks/bench_3c_bose_hubbard.py`` (verified JSON: ``benchmarks/results/bench_3c_bose_hubbard.json``).
