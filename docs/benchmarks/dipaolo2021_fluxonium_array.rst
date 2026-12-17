Fluxonium Superinductor Scaling & Array Dispersion (Di Paolo 2021 & Sorokanich 2024)
====================================================================================

Motivation
----------

Fluxonium qubits employ series arrays of :math:`N_J \sim 40\text{--}180` Josephson
junctions (JJs) as compact superinductors. Replacing the array with a single bare inductor
:math:`E_L^{\mathrm{bare}} = E_J^a / N_J` omits collective plasma excitations,
nonlinear zero-point superinductance renormalization, and coherent quantum phase slips
(CQPS) across the array junctions (Di Paolo *et al.*, 2021), yet direct many-body modeling
spans Hilbert spaces up to :math:`9^{180} \approx 5.7 \times 10^{171}` states.

This benchmark validates ``cirten`` across six tiers, with direct quantitative comparison
against vector-PDF reference curves extracted from Di Paolo *et al.* (arXiv:1912.01018)
Figs. 2(a), 3 (bottom panel), 4(a), and 6 (Appendix B.3): a small-chain exact
diagonalization (ED) oracle (:math:`N_J = 4`, spectra and charge matrix elements), the
closed-form linear array dispersion of Sorokanich *et al.* (2024) (:math:`N_J = 20`), the
:math:`N_J = 40` flux sweep and zero-flux convergence study of Di Paolo Fig. 4(a), the
:math:`N_J = 40` half-flux CQPS charge dispersion of Di Paolo Fig. 3
(:math:`z \in [0.06, 0.14]`), the :math:`N_J = 120` heavy-fluxonium scaling test of
Di Paolo Fig. 2(a) (:math:`E_J^b / h = 7.5\ \mathrm{GHz}`, :math:`C_J^b = 40\ \mathrm{fF}`),
and the :math:`N_J = 180` heavy-fluxonium transition matrix-element benchmark of Di Paolo
Fig. 6 (:math:`|\langle i | \hat{n} | j \rangle|`, :math:`|\langle i | \cos\hat{\phi} | j \rangle|`,
and :math:`|\langle i | \sin\hat{\phi} | j \rangle|`).

System and Hamiltonian
----------------------

The Di Paolo fluxonium loop is the ungrounded-island limit (:math:`C_0 = 0`, zero stray
capacitance from array islands to ground) of the JJ-array circuit in
:doc:`rui2025_jj_array`: :math:`N_J` identical array junctions :math:`(E_J^a, E_C^a)`
closed by a small ("black-sheep") junction :math:`(E_J^b, E_C^b)` and threaded by external
flux :math:`\Phi_{\mathrm{ext}}`. In branch phases :math:`\theta_i = \phi_{i-1} - \phi_i`
and conjugate Cooper-pair numbers :math:`n_i` with uniform offset charge :math:`n_g`
(Di Paolo Eq. A7 / Eq. 3, in GHz with :math:`h = 1`),

.. math::

   H = 4 \sum_{i,j=1}^{N_J} (E_{\mathrm{cap}})_{ij}\, (n_i - n_g)(n_j - n_g)
       - E_J^a \sum_{i=1}^{N_J} \cos\theta_i
       - E_J^b \cos\!\left(\sum_{i=1}^{N_J} \theta_i + 2\pi \frac{\Phi_{\mathrm{ext}}}{\Phi_0}\right),

where :math:`E_{\mathrm{cap}}` is the exact :math:`N_J \times N_J` branch
inverse-capacitance matrix. Array junctions are parameterized by plasma frequency
:math:`\omega_p / 2\pi = \sqrt{8 E_J^a E_C^a} / h` and dimensionless impedance
:math:`z = Z_J / R_Q = \pi^{-1}\sqrt{2 E_C^a / E_J^a}` (with superconducting resistance
quantum :math:`R_Q = h / (4 e^2) \approx 6.45\ \mathrm{k}\Omega`), so
:math:`E_C^a = (\pi z / 4)\,(\omega_p / 2\pi)` and
:math:`E_J^a = (\omega_p / 2\pi) / (2\pi z)`.

Tracing out the :math:`N_J - 1` harmonic array modes yields Di Paolo's effective
single-mode Hamiltonian (Eq. 4),

.. math::

   H' = 4 E_C^{\mathrm{eff}} n'^2
        - N_J^2 E_L^{\mathrm{ren}} \cos(\varphi' / N_J)
        - E_J^b \cos\!\left(\varphi' + 2\pi \frac{\Phi_{\mathrm{ext}}}{\Phi_0}\right),

with :math:`E_C^{\mathrm{eff}} = (1 / E_C^b + 1 / (N_J E_C^a))^{-1}`, bare inductive energy
:math:`E_L^{\mathrm{bare}} = E_J^a / N_J`, and zero-point renormalized superinductance
:math:`E_L^{\mathrm{ren}} = (E_J^a / N_J)\exp\!\bigl(-\frac{1}{2}(1 - 1/N_J)\pi z\bigr)`
(reducing in the large-:math:`N_J` quadratic limit to
:math:`\frac{1}{2} E_L^{\mathrm{ren}} \varphi'^2` with
:math:`E_L^{\mathrm{ren}} \approx (E_J^a / N_J) e^{-\pi z / 2}`). At half flux
(:math:`\Phi_{\mathrm{ext}} = 0.5\,\Phi_0`), perturbative CQPS across a homogeneous
:math:`N_J`-junction array predicts a total charge dispersion
(Di Paolo Eq. 6; Koch *et al.*, 2007; Manucharyan *et al.*, 2012)

.. math::

   \frac{|\Delta \omega_{01}|}{2\pi}
   = 2 N_J \epsilon_0 \, |\langle T \rangle_1 - \langle T \rangle_0|,
   \qquad
   \epsilon_0 = \frac{8\sqrt{2}}{\pi\sqrt{z}}\, \frac{\omega_p}{2\pi} e^{-4 / (\pi z)},
   \qquad
   T = e^{-i 2\pi n'},

which holds for :math:`z \lesssim 0.1` and breaks down once the collective phase-slip
amplitude :math:`N_J \epsilon_0` approaches the half-flux tunnel splitting.

For the open-chain dispersion oracle (Sorokanich *et al.*, :math:`N_J = 20`,
:math:`E_J^b = 0`, zero shunt capacitance, and uniform node-to-ground charging energy
:math:`E_g`), linearized normal modes obey the exact path-Laplacian dispersion

.. math::

   \omega_k = \omega_p \sqrt{\frac{\lambda_k}{\lambda_k + E_C^a / E_g}},
   \qquad
   \lambda_k = 4 \sin^2\!\left(\frac{\pi k}{2(N_J + 1)}\right),
   \qquad k = 1, \dots, N_J.

Method
------

- **Built-in cirten capabilities:** :class:`~cirten.Site` and :class:`~cirten.MPOBuilder`
  assemble local junction energies (:meth:`~cirten.MPOBuilder.add_local`), SVD-compressed
  capacitive couplings :math:`8(E_{\mathrm{cap}})_{ij}(n_i - n_g)(n_j - n_g)`
  (:meth:`~cirten.MPOBuilder.add_bilinear`), and the exact :math:`N_J`-site black-sheep
  cosine string (:meth:`~cirten.MPOBuilder.add_string`, preserving real ``float64`` tensors
  at :math:`\Phi_{\mathrm{ext}} / \Phi_0 \in \{0, 0.5\}`). Because :math:`C_0 = 0` makes
  :math:`E_{\mathrm{cap}}` diagonal-plus-rank-1, :meth:`~cirten.MPOBuilder.build` with
  ``compress=True`` yields exact matrix product operator (MPO) bond dimension :math:`D = 5`
  independent of :math:`N_J`. Solvers use :func:`~cirten.exact_diag` (:math:`N_J = 4`),
  density matrix renormalization group (:func:`~cirten.dmrg`, bond dimension
  ``max_bond_dim`` denoted :math:`\chi` in plots and tables)—using 4-state multi-target
  DMRG (MTDMRG, ``multitarget=True``) at :math:`N_J = 4`, orthogonalized multi-state DMRG
  at :math:`N_J = 40, 120, 180`, and ground-state DMRG at :math:`N_J = 20` with exact
  energy-variance diagnostics :math:`\sigma_E`—:func:`~cirten.transition_elements` for
  charge matrix elements :math:`|\langle i | \hat{n} | j \rangle|` (with
  :math:`\hat{n} = \frac{1}{N_J}\sum_{k=1}^{N_J} \hat{n}_k`) alongside exact string MPOs
  for :math:`\cos\hat{\phi}` and :math:`\sin\hat{\phi}` (:math:`\hat{\phi} = \sum_k \hat{\theta}_k`),
  and :func:`~cirten.tangent_excitations` for finite-MPS quasiparticle excitation ansatz
  (QEA) modes at :math:`N_J = 20`.
- **Benchmark-side setup:** Exact branch capacitance inversion for :math:`E_{\mathrm{cap}}`
  and local charge-basis diagonalization shared with :doc:`rui2025_jj_array`, plus the
  analytical path-Laplacian dispersion oracle, a harmonic-oscillator single-mode fluxonium
  diagonalizer evaluating both quadratic and Di Paolo Eq. (4)/Eq. (B12) spectra, matrix
  elements, and :math:`\langle T \rangle_k` for Eq. (6), and exact vector-PDF reference
  curves extracted from Di Paolo *et al.* (arXiv:1912.01018) Figs. 2(a), 3 (bottom panel),
  4(a), and 6 via ``pdftocairo -svg`` calibrated linearly to major axis ticks and visually
  verified by marker-to-PNG overlays. For Fig. 3 CQPS sweeps, local cutoff :math:`d = 12`
  avoids splitting above-barrier near-degenerate charge doublets at :math:`n_g = 0.5`,
  removing a :math:`\sim 0.1\ \mathrm{MHz}` basis artifact that appears at odd :math:`d = 9`.

Results and Verification
------------------------

.. figure:: _figures/dipaolo2021_fluxonium_results.svg
   :width: 98%
   :align: center

   Direct quantitative comparison against vector-PDF curves from Di Paolo *et al.* (2021)
   (open dark squares). **(a)** :math:`N_J = 40` flux sweep (Fig. 4a): ``cirten``
   :math:`f_{01}` and :math:`f_{02}` match Di Paolo DMRG within :math:`0.10\text{--}0.28\ \mathrm{MHz}`
   (:math:`f_{01}`) and :math:`0.47\text{--}1.26\ \mathrm{MHz}` (:math:`f_{02}`), while
   explicit :math:`d, \chi` convergence scans prove the :math:`119.8\ \mathrm{MHz}` zero-flux
   offset below Eq. (4) is genuine multi-mode hybridization. **(b)** :math:`N_J = 40`
   half-flux CQPS charge dispersion (Fig. 3, :math:`d = 12`): ``cirten`` matches Di Paolo
   DMRG to :math:`0.012\%\text{--}0.031\%` across :math:`z \in [0.08, 0.14]` and captures
   the nonperturbative turnover below Eq. (6) at :math:`z = 0.14`. **(c)** :math:`N_J = 120`
   heavy-fluxonium flux sweep (Fig. 2a, :math:`\dim \approx 3.2 \times 10^{114}`, exact
   :math:`D = 5`, :math:`\chi = 48`): ``cirten`` converges within :math:`\le 0.13\ \mathrm{MHz}`
   across :math:`\chi = 24 \to 48` and matches Di Paolo DMRG within :math:`0.04\text{--}2.50\ \mathrm{MHz}`
   (including the :math:`7.05\ \mathrm{MHz}` half-flux splitting and :math:`4.781\ \mathrm{GHz}`
   :math:`f_{02}` plasmon). **(d)** :math:`N_J = 180` heavy-fluxonium charge matrix
   elements (Fig. 6, :math:`\dim \approx 9^{180}`, exact :math:`D = 5`) via
   :func:`~cirten.transition_elements`: ``cirten`` captures the sharp plasmon--fluxon
   crossing between :math:`0.25\,\Phi_0` and :math:`0.40\,\Phi_0`, matches all 26 published
   Fig. 6 DMRG matrix elements (:math:`|\hat{n}|`, :math:`|\cos\hat{\phi}|`,
   :math:`|\sin\hat{\phi}|`) to :math:`\le 0.00224`, and converges across
   :math:`\chi = 32 \to 48` to :math:`\le 3.05 \times 10^{-5}` (:math:`\sigma_E \le 3.5\ \mathrm{MHz}`).

All six tiers pass (``passed: true``, Tiers 1--5 wall time ``6673.60 s`` across 34 parallel
solves on 16 CPU workers; Tier 6 wall time ``14640.95 s`` across 6 parallel :math:`N_J = 180`
solves on 6 Linux x86_64 workers).

- **ED and Sorokanich oracles:** At :math:`N_J = 4`, 4-state MTDMRG matches
  :func:`~cirten.exact_diag` to :math:`7.11 \times 10^{-14}\ \mathrm{GHz}` on energies and
  :math:`2.79 \times 10^{-15}` on charge matrix elements via
  :func:`~cirten.transition_elements`. At :math:`N_J = 20`, linearized normal modes match
  Sorokanich *et al.*'s analytical dispersion to :math:`8.71 \times 10^{-8}\ \mathrm{GHz}`
  while nonlinear QEA exhibits the expected :math:`1.24\%` anharmonic redshift.
- **Di Paolo Fig. 4(a) and resolution of the zero-flux residual:** Across
  :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`, ``cirten`` DMRG
  (:math:`d = 9, \chi = 32`) reproduces Di Paolo Fig. 4(a)'s published DMRG transitions
  within :math:`0.10\text{--}0.28\ \mathrm{MHz}` on :math:`f_{01}` and
  :math:`0.47\text{--}1.26\ \mathrm{MHz}` on :math:`f_{02}`, while our Eq. (4) single-mode
  diagonalizer reproduces Di Paolo's dashed single-mode curve within :math:`0.4\ \mathrm{MHz}`.
  At :math:`\Phi_{\mathrm{ext}} = 0`, explicit convergence scans prove that the
  :math:`108.8\ \mathrm{MHz}` offset below quadratic :math:`E_L^{\mathrm{ren}}`
  (:math:`119.8\ \mathrm{MHz}` below Eq. 4) is **genuine multi-mode array physics**
  (hybridization with the :math:`\sim 40` array modes near
  :math:`\omega_p/2\pi = 12.5\ \mathrm{GHz}`), not numerical truncation: raising
  :math:`d = 7 \to 9 \to 11 \to 13` at :math:`\chi = 32` shifts :math:`f_{01}` by
  :math:`1.31\ \mathrm{MHz} \to 26.7\ \mathrm{kHz} \to 52\ \mathrm{Hz}` (converging to
  :math:`8.380225\ \mathrm{GHz}`, :math:`0.075\ \mathrm{MHz}` from Di Paolo's
  :math:`8.3803\ \mathrm{GHz}`), and raising :math:`\chi = 32 \to 48 \to 64` at
  :math:`d = 9` shifts :math:`f_{01}` by only :math:`24\ \mathrm{Hz} \to 0.62\ \mathrm{Hz}`
  while reducing :math:`\sigma_E` from :math:`2.14` to :math:`0.058\ \mathrm{MHz}`.
  (At too-small :math:`\chi = 24`, :math:`f_{01}` is already within :math:`1\ \mathrm{kHz}`,
  but the orthogonalized third state skips the near-degenerate :math:`8.537\ \mathrm{GHz}`
  fluxonium level to an array mode at :math:`11.564\ \mathrm{GHz}`, showing why
  :math:`\chi \ge 32` is required for :math:`f_{02}`.)
- **Di Paolo Fig. 3 CQPS charge dispersion:** Across :math:`z \in \{0.06, 0.08, 0.10, 0.12, 0.14\}`
  at :math:`d = 12`, ``cirten`` reproduces Di Paolo's full-DMRG half-flux charge dispersion
  over nearly five orders of magnitude—from :math:`0.00896` vs. :math:`0.00834\ \mathrm{MHz}`
  at :math:`z = 0.06` (:math:`0.62\ \mathrm{kHz}` absolute difference) to
  :math:`1.2103, 23.0568, 160.240, 533.703\ \mathrm{MHz}` vs.
  :math:`1.2100, 23.0497, 160.199, 533.765\ \mathrm{MHz}` for :math:`z = 0.08\text{--}0.14`
  (:math:`0.012\%\text{--}0.031\%` relative error!). Bond-dimension checks
  (:math:`\chi = 32 \to 48` at :math:`z \in \{0.06, 0.10, 0.14\}`) shift the dispersion by
  :math:`\le 0.72\ \mathrm{kHz}` while cutting :math:`\sigma_E` to
  :math:`0.06\text{--}2.41\ \mathrm{MHz}`. Our analytical Eq. (6) matches Di Paolo's plotted
  Eq. (6) single-mode curve to :math:`\le 0.032\%` across all five impedances, and DMRG
  cleanly captures the nonperturbative turnover at :math:`z = 0.14`
  (:math:`533.70` vs. :math:`1063.35\ \mathrm{MHz}` perturbative).
- **Di Paolo Fig. 2(a) heavy fluxonium:** With exact Fig. 2 parameters
  (:math:`N_J = 120`, :math:`E_J^b/h = 7.5\ \mathrm{GHz}`, :math:`C_J^b = 40\ \mathrm{fF}`,
  :math:`d = 9`, exact MPO :math:`D = 5`), ``cirten`` converges between :math:`\chi = 24`
  and :math:`48` to :math:`\le 0.13\ \mathrm{MHz}` across all four flux points while
  reducing ground-state :math:`\sigma_E` by :math:`\sim 60\times` to
  :math:`0.95\text{--}1.13\ \mathrm{MHz}`. At :math:`\Phi_{\mathrm{ext}}/\Phi_0 = 0.4`,
  full DMRG matches Di Paolo Fig. 2(a) to :math:`0.04\ \mathrm{MHz}`
  (:math:`3.52474` vs. :math:`3.5247\ \mathrm{GHz}`, compared with :math:`3.6697\ \mathrm{GHz}`
  bare—a :math:`145\ \mathrm{MHz}` renormalization shift); at :math:`0.5\,\Phi_0`, it
  resolves both the :math:`7.05\ \mathrm{MHz}` tunnel splitting (paper :math:`7.2\ \mathrm{MHz}`)
  and the :math:`4.7811\ \mathrm{GHz}` plasmon (paper :math:`4.7797\ \mathrm{GHz}`). The
  remaining :math:`2.0\text{--}2.5\ \mathrm{MHz}` (:math:`0.04\%\text{--}0.05\%`) offset on
  the plasmon at :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25\}` reflects our :math:`d = 9`
  cutoff versus Di Paolo's :math:`d = 15`. (Note that Di Paolo's Fig. 2 caption prints
  :math:`E_L/h \simeq 1.27\ \mathrm{GHz}`, whereas the curves actually plotted in Fig. 2a
  correspond to the stated :math:`N_J = 120` circuit parameters with
  :math:`E_L^{\mathrm{ren}}/h = 1.0548\ \mathrm{GHz}`.)
- **Di Paolo Fig. 6 (:math:`N_J = 180`) transition matrix elements:** Extending to the
  :math:`N_J = 180` heavy fluxonium of Di Paolo Appendix B.3
  (:math:`\dim = 9^{180} \approx 5.7 \times 10^{171}`, exact compressed MPO :math:`D = 5`),
  3-state orthogonalized DMRG evaluates :math:`|\langle i | \hat{n} | j \rangle|` via
  :func:`~cirten.transition_elements` and :math:`|\langle i | \cos\hat{\phi} | j \rangle|`,
  :math:`|\langle i | \sin\hat{\phi} | j \rangle|` via exact string MPOs across
  :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`. Across all 26 published
  Fig. 6 DMRG matrix elements, ``cirten`` agrees to :math:`\le 0.00224`
  (:math:`0.00031\text{--}0.00034` on :math:`|n_{ij}|` for :math:`\Phi_{\mathrm{ext}} \ge 0.25\,\Phi_0`,
  and :math:`0.00224` on :math:`|n_{12}|` at :math:`\Phi_{\mathrm{ext}} = 0` due to
  :math:`d = 9` vs. Di Paolo's :math:`d = 15`), while reproducing :math:`f_{01}` within
  :math:`0.26\text{--}3.23\ \mathrm{MHz}` (including the :math:`2.96\ \mathrm{MHz}`
  half-flux splitting) and capturing the sharp plasmon--fluxon crossing between
  :math:`0.25\,\Phi_0` and :math:`0.40\,\Phi_0` (:math:`|n_{01}|: 0.8112 \to 0.0030`,
  :math:`|n_{02}|: 0.0066 \to 0.8033`, and :math:`|n_{12}| = 0.7936` at :math:`0.5\,\Phi_0`).
  Bond-dimension checks (:math:`\chi = 32 \to 48` at :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0.25, 0.4\}`)
  shift :math:`f_{01}` by only :math:`0.39\text{--}28.1\ \mathrm{kHz}` and
  :math:`|n_{ij}|` by :math:`6.31 \times 10^{-6}\text{--}3.05 \times 10^{-5}` while
  reducing :math:`\sigma_E` :math:`\sim 20\times` to :math:`1.97\text{--}3.46\ \mathrm{MHz}`.

.. list-table:: Verified metrics across all six tiers (``benchmarks/results/bench_2b_dipaolo2021_fluxonium_array.json``; exact :math:`D = 5` on all :math:`C_0 = 0` runs).
   :header-rows: 1
   :widths: 22 18 28 32

   * - Tier & Device
     - Key Regime
     - ``cirten`` Result
     - Paper Reference / Convergence Check
   * - ED oracle (:math:`N_J = 4`)
     - :math:`\Phi_{\mathrm{ext}} = 0.35\,\Phi_0`, :math:`d = 5, \chi = 32`
     - 4-state MTDMRG + :func:`~cirten.transition_elements`
     - Max err vs. ED: :math:`7.11 \times 10^{-14}\ \mathrm{GHz}` (:math:`E`), :math:`2.79 \times 10^{-15}` (:math:`|n_{ij}|`)
   * - Sorokanich (:math:`N_J = 20`)
     - Open chain (:math:`E_J^b = 0`), :math:`d = 5, \chi = 16`
     - QEA :math:`31.6337, 36.9873, 38.3125\ \mathrm{GHz}`
     - Linear match :math:`8.71 \times 10^{-8}\ \mathrm{GHz}`; QEA redshift :math:`1.24\%` vs. :math:`32.0300, 37.4523, 38.7945\ \mathrm{GHz}`
   * - Di Paolo Fig. 4(a) (:math:`N_J = 40`)
     - :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`, :math:`d = 9, \chi = 32`
     - :math:`f_{01} = 8.3802, 4.2762, 1.7384, 0.3233\ \mathrm{GHz}`; :math:`f_{02} = 8.5365, 10.2557, 9.8012, 9.2832\ \mathrm{GHz}`
     - Vs. Fig. 4(a) DMRG: :math:`0.10\text{--}0.28\ \mathrm{MHz}` (:math:`f_{01}`), :math:`0.47\text{--}1.26\ \mathrm{MHz}` (:math:`f_{02}`); :math:`\Phi_{\mathrm{ext}} = 0` conv.: :math:`d = 11 \to 13` is :math:`52\ \mathrm{Hz}`, :math:`\chi = 32 \to 64` is :math:`25\ \mathrm{Hz}` (:math:`\sigma_E = 0.058\ \mathrm{MHz}`)
   * - Di Paolo Fig. 3 CQPS (:math:`N_J = 40`)
     - :math:`z \in \{0.06, 0.08, 0.10, 0.12, 0.14\}`, :math:`\Phi_{\mathrm{ext}} = 0.5\,\Phi_0`, :math:`d = 12`
     - :math:`|\Delta\omega_{01}|/2\pi = 0.00896, 1.2103, 23.0568, 160.240, 533.703\ \mathrm{MHz}` (:math:`\chi = 32`)
     - Vs. Fig. 3 DMRG (:math:`0.00834, 1.2100, 23.0497, 160.199, 533.765\ \mathrm{MHz}`): :math:`0.62\ \mathrm{kHz}` at :math:`z = 0.06`, :math:`0.012\%\text{--}0.031\%` for :math:`z \ge 0.08`; :math:`\chi = 32 \to 48` diff :math:`\le 0.72\ \mathrm{kHz}`
   * - Di Paolo Fig. 2(a) (:math:`N_J = 120`)
     - :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`, :math:`d = 9, \chi = 48`, :math:`\dim \approx 3.2 \times 10^{114}`
     - :math:`f_{01} = 5.2845, 5.1972, 3.5247, 0.00705\ \mathrm{GHz}` (:math:`0.5\,\Phi_0` :math:`f_{02} = 4.7811\ \mathrm{GHz}`; :math:`\sigma_E = 0.95\text{--}1.13\ \mathrm{MHz}`)
     - :math:`\chi = 24` vs. :math:`48`: :math:`0.005\text{--}0.126\ \mathrm{MHz}`; vs. Fig. 2(a) DMRG (:math:`5.2820, 5.1952, 3.5247, 0.0072\ \mathrm{GHz}`): :math:`0.04\text{--}2.50\ \mathrm{MHz}` (:math:`0.5\,\Phi_0` :math:`f_{02}` diff :math:`1.40\ \mathrm{MHz}`)
   * - Di Paolo Fig. 6 (:math:`N_J = 180`)
     - :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`, :math:`d = 9, \chi = 32, 48`, :math:`\dim \approx 9^{180}`
     - :math:`f_{01} = 5.1466, 5.1010, 2.4810, 0.00296\ \mathrm{GHz}`; :math:`|n_{01}| = 0.8157, 0.8112, 0.0030, 0.0021`; :math:`|n_{02}| = 0, 0.0066, 0.8033, 0.0108`; :math:`|n_{12}| = 1.0854, 0.0133, 0.0182, 0.7936`
     - All 26 Fig. 6 ME (:math:`|\hat{n}|, |\cos\hat{\phi}|, |\sin\hat{\phi}|`) err :math:`\le 0.00224` (:math:`|n_{ij}| \le 3.4\times 10^{-4}` for :math:`\Phi \ge 0.25`); :math:`f_{01}` diff :math:`0.26\text{--}3.23\ \mathrm{MHz}`; :math:`\chi = 32 \to 48`: :math:`\Delta f_{01} \le 28.1\ \mathrm{kHz}`, :math:`\Delta|n_{ij}| \le 3.05\times 10^{-5}` (:math:`\sigma_E = 1.97\text{--}3.46\ \mathrm{MHz}`)

.. raw:: html

   <details class="cirten-params">
   <summary>Model, reference-extraction, and solver parameters (Appendix)</summary>

.. list-table:: Circuit parameters, vector-PDF extraction provenance, and solver settings in ``bench_2b_dipaolo2021_fluxonium_array.py``.
   :header-rows: 1
   :widths: 24 76

   * - Category
     - Setting
   * - Physical constant & local basis
     - :math:`e^2 / (2h) = 19.370155\ \mathrm{GHz}\cdot\mathrm{fF}`; local charge-basis cutoff :math:`|n| \le 25` truncated to :math:`d \in \{5, 7, 9, 11, 12, 13\}`; MPO compression ``rtol = abs_tol = 1e-13``; single-mode fluxonium reference diagonalized in an :math:`n_{\mathrm{osc}} = 100\text{--}120` harmonic-oscillator basis
   * - Vector-PDF reference extraction
     - Di Paolo *et al.* (arXiv:1912.01018) Figs. 2(a), 3 (bottom panel, after Ghostscript ``pdfwrite`` sanitization of page 7), 4(a), and 6 (Appendix B.3 circle centers) parsed from ``pdftocairo -svg`` paths, linearly calibrated to major axis ticks (calibration residuals :math:`\le 9.87 \times 10^{-5}\ \mathrm{GHz}`, :math:`1.20 \times 10^{-5}\,\Phi_0`, :math:`2.52 \times 10^{-4}` decades) and verified visually against 200-dpi PNG overlays
   * - Tier 1: ED oracle (:math:`N_J = 4`)
     - :math:`C_0 = 0`, :math:`E_J^a = 22.1`, :math:`E_C^a = 0.883`, :math:`E_J^b = 8.9`, :math:`E_C^b = 2.58\ \mathrm{GHz}`, :math:`\Phi_{\mathrm{ext}} = 0.35\,\Phi_0`, :math:`d = 5`; ``exact_diag(n_states=4)`` vs. ``dmrg(n_states=4, multitarget=True, max_bond_dim=32, max_sweeps=25)``
   * - Tier 2: Sorokanich (:math:`N_J = 20`)
     - Open chain (:math:`E_J^b = 0`, :math:`E_C^b = 10^9\ \mathrm{GHz}` for zero shunt capacitance), :math:`E_J^a = 400.0`, :math:`E_C^a = 0.5`, uniform ground :math:`E_g^a = E_g^{b0} = E_g^{bn} = 40.0\ \mathrm{GHz}`, :math:`d = 5`; ``dmrg(max_bond_dim=16, tol_energy=1e-10)`` + ``tangent_excitations(n_excitations=4, tol=1e-7)``
   * - Tier 3: Di Paolo Fig. 4(a) (:math:`N_J = 40`)
     - :math:`C_0 = 0`, :math:`z = 0.09`, :math:`\omega_p/2\pi = 12.5\ \mathrm{GHz}` (:math:`E_J^a = 22.1049`, :math:`E_C^a = 0.8836\ \mathrm{GHz}`), :math:`E_J^b = 8.9\ \mathrm{GHz}`, :math:`C_J^b = 7.5\ \mathrm{fF}` (:math:`E_C^b = 2.5827\ \mathrm{GHz}`), :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`; flux sweep at :math:`d = 9`, ``dmrg(n_states=3, max_bond_dim=32, max_sweeps=22, tol_energy=1e-8, tol_entropy=1e-4)``; zero-flux convergence scan over :math:`d \in \{7, 9, 11, 13\}` at ``max_bond_dim=32`` and ``max_bond_dim`` :math:`\in \{24, 32, 48, 64\}` at :math:`d = 9`
   * - Tier 4: Di Paolo Fig. 3 CQPS (:math:`N_J = 40`)
     - :math:`C_0 = 0`, :math:`C_J^b = 7.5\ \mathrm{fF}`, :math:`E_J^b = 8.9\ \mathrm{GHz}`, :math:`\omega_p/2\pi = 12.5\ \mathrm{GHz}`, :math:`\Phi_{\mathrm{ext}} = 0.5\,\Phi_0`, :math:`n_g \in \{0, 0.5\}`, :math:`z \in \{0.06, 0.08, 0.10, 0.12, 0.14\}`, :math:`d = 12`; ``dmrg(n_states=2, max_bond_dim=32, max_sweeps=20, tol_energy=1e-10, tol_entropy=1e-4)`` plus ``max_bond_dim=48`` convergence checks at :math:`z \in \{0.06, 0.10, 0.14\}`
   * - Tier 5: Di Paolo Fig. 2(a) (:math:`N_J = 120`)
     - :math:`C_0 = 0`, :math:`z = 0.03`, :math:`\omega_p/2\pi = 25.0\ \mathrm{GHz}` (:math:`E_J^a = 132.6291`, :math:`E_C^a = 0.5890\ \mathrm{GHz}`), :math:`E_J^b = 7.5\ \mathrm{GHz}`, :math:`C_J^b = 40.0\ \mathrm{fF}` (:math:`E_C^b = 0.4843\ \mathrm{GHz}`), :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`, :math:`d = 9`; ``dmrg(n_states=2)`` (``n_states=3`` at :math:`0.5\,\Phi_0`) at ``max_bond_dim=24`` (``tol_energy=1e-7``) and ``max_bond_dim=48`` (``tol_energy=1e-8``), ``max_sweeps=20, tol_entropy=1e-4``
   * - Tier 6: Di Paolo Fig. 6 (:math:`N_J = 180`)
     - Same heavy-fluxonium junction parameters as Tier 5 at :math:`N_J = 180` (:math:`d = 9`, exact :math:`D = 5`), :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.25, 0.4, 0.5\}`; ``dmrg(n_states=3, max_bond_dim=32, max_sweeps=20, tol_energy=1e-7, tol_entropy=1e-4)`` plus ``max_bond_dim=48`` (``tol_energy=1e-8``) convergence checks at :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0.25, 0.4\}`; charge matrix elements via ``transition_elements(..., "n_shift", coeffs=1/N_J)`` and :math:`\cos\hat{\phi}/\sin\hat{\phi}` via exact string MPOs

.. raw:: html

   </details>

References
----------

- A. Di Paolo, T. E. Baker, A. Foley, D. Sénéchal, and A. Blais, *Efficient modeling of
  superconducting quantum circuits with tensor networks*, npj Quantum Information **7**,
  11 (2021), arXiv:1912.01018.
- S. Sorokanich, M. Hays, and N. C. Warrington, *Exact and approximate fluxonium array
  modes*, Phys. Rev. B **110**, 125404 (2024), arXiv:2406.18492.
- V. E. Manucharyan, N. A. Masluk, A. Kamal, J. Koch, L. I. Glazman, and M. H. Devoret,
  *Evidence for coherent quantum phase slips across a Josephson junction array*, Phys. Rev.
  B **85**, 024521 (2012).
- J. Koch, T. M. Yu, J. Gambetta, A. A. Houck, D. I. Schuster, J. Majer, A. Blais, M. H.
  Devoret, S. M. Girvin, and R. J. Schoelkopf, *Charge-insensitive qubit design derived
  from the Cooper pair box*, Phys. Rev. A **76**, 042319 (2007).
- Benchmark script: ``benchmarks/bench_2b_dipaolo2021_fluxonium_array.py`` (verified JSON:
  ``benchmarks/results/bench_2b_dipaolo2021_fluxonium_array.json``).
