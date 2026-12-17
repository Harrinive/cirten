Real-Space Waveguide QED & Dicke Superradiance (Goto 2025)
==========================================================

Motivation
----------

Superconducting qubits coupled to a shared one-dimensional microwave waveguide enable
frequency-multiplexed readout, long-distance entanglement transfer, and collective
radiative dynamics. Conventional frequency-space matrix product state (MPS) treatments
turn local qubit--waveguide couplings into long-range interactions whose range grows with
the number of qubits :math:`N_q`, whereas naive tight-binding real-space resonator arrays
distort the linear electromagnetic dispersion. Goto (2025) resolves both obstacles by
modeling the waveguide directly in real space as a grounded discrete :math:`LC`
transmission line whose Bogoliubov excitations recover linear dispersion
:math:`\omega_n \approx c k_n`, retaining full counter-rotating terms and non-Markovian
retardation without rotating-wave or Markovian approximations.

This benchmark validates ``cirten``'s real-time time-dependent variational principle
(:func:`~cirten.tdvp`) alongside 1-site strictly single-site subspace expansion (3S)
density matrix renormalization group (:func:`~cirten.dmrg`) and tangent-space
quasiparticle excitation ansatz (:func:`~cirten.tangent_excitations`) across four tiers:
an exact :math:`N = 3` matrix-exponential oracle, the bare :math:`N = 200` Bogoliubov
vacuum and :math:`N = 40` linear dispersion check, single-qubit spontaneous emission,
real-space photon wavepacket propagation, and open-boundary revival at
:math:`t_r = 10\pi / \omega_q` (Goto Figs. 4a--b), and multi-qubit collective Dicke
superradiance for :math:`N_q = 1, 2, 3` against both Goto Figs. 6(a--b) and the exact
Markovian :math:`N_q = 2` analytical solution (Goto Eqs. 25--26).

System and Hamiltonian
----------------------

Discretizing a grounded transmission line of capacitance per unit length :math:`C`,
inductance per unit length :math:`L`, and unit cell :math:`\Delta x` across :math:`N`
interior flux nodes with Dirichlet boundary conditions :math:`\hat{\phi}_0 = \hat{\phi}_{N+1} = 0`
yields coupled local bosonic modes :math:`\hat{a}_i` with bare frequency
:math:`\omega = 1 / (\sqrt{LC}\Delta x) = c / \Delta x` (Goto Eqs. 4 and 16,
:math:`\hbar = 1`):

.. math::

   \hat{H}
   = \sum_{n=1}^{N_q} \left[
       \frac{\omega_q}{2} \hat{Z}_n
       + g \hat{X}_n (\hat{a}_{i_n}^\dagger + \hat{a}_{i_n})
     \right]
   + \sqrt{2}\,\omega \left[
       \sum_{i=1}^{N} \hat{a}_i^\dagger \hat{a}_i
       - \frac{1}{4} \sum_{i=1}^{N-1}
         (\hat{a}_i^\dagger + \hat{a}_i)(\hat{a}_{i+1}^\dagger + \hat{a}_{i+1})
     \right].

Without qubits (:math:`g = 0`), a sine-mode Bogoliubov transformation diagonalizes
:math:`\hat{H}_{\mathrm{WG}}` into elementary excitations
:math:`\omega_n = 2\omega \sin(k_n \Delta x / 2)` with :math:`k_n \Delta x = \pi n / (N + 1)`
and ground-state energy :math:`E_0^{\mathrm{WG}} = \frac{1}{2}\sum_{n=1}^{N}\omega_n - \frac{\sqrt{2}}{2}\omega N`.
Following Goto Secs. V--VI, we set :math:`\omega_q = 1`, :math:`\omega = 40\omega_q / (2\pi)`
(:math:`\Delta x = \lambda_q / 40`), inductive coupling :math:`g = 0.07\,\omega_q`, and
local Fock dimension :math:`d = N_{\max} + 1 = 13` (:math:`N_{\max} = 12`).

.. figure:: _figures/goto2025_waveguide_qed_schematic.svg
   :align: center

   Discrete grounded :math:`LC` transmission line (:math:`N = 200` interior nodes,
   :math:`\phi_0 = \phi_{N+1} = 0`, :math:`\Delta x = \lambda_q / 40`, :math:`d = 13`
   local Fock states) inductively coupled at consecutive central nodes
   :math:`i_1, \dots, i_{N_q}` to :math:`N_q = 1\text{--}3` two-level qubits.

Initializing the coupled Bogoliubov ground state :math:`\lvert \psi_0 \rangle` via DMRG
and exciting all qubits with local :math:`\pi`-pulses
:math:`\lvert \psi(0) \rangle = \prod_{n=1}^{N_q} (-i \hat{Y}_n)\lvert \psi_0 \rangle`,
the averaged excited population and Heisenberg-equation instantaneous decay rate are
(Goto Eqs. 20--24)

.. math::

   \bar{P}_{N_q}(t) = \frac{1}{N_q} \sum_{n=1}^{N_q} \frac{\langle \hat{Z}_n(t) \rangle + 1}{2},
   \qquad
   \gamma_n(t) = -\frac{1}{P_n(t)}\,\frac{d P_n}{dt},
   \qquad
   \frac{d P_n}{dt} = g \langle \hat{Y}_n (\hat{a}_{i_n}^\dagger + \hat{a}_{i_n}) \rangle.

For a single qubit at the center of an :math:`N = 200` waveguide, emitted excitations
travel at speed :math:`c = \omega \Delta x`, reflect from the grounded ends at
:math:`t = 5\pi / \omega_q`, and return to revive the qubit at the exact round-trip time
:math:`t_r = N / \omega = 10\pi / \omega_q \approx 31.416 / \omega_q`. On the
reflection-free window :math:`t \le 30 / \omega_q`, an :math:`N = 200` waveguide is
causally identical to Goto Fig. 6's :math:`N = 400` waveguide. For :math:`N_q = 2`
adjacent qubits in the Markovian limit with single-qubit rate :math:`\gamma`, Dicke
superradiance predicts :math:`P_{\mathrm{Markov}}(t) = (1 + \gamma t) e^{-2\gamma t}`
(Goto Eq. 25), and for general :math:`N_q` the averaged decay rate obeys the linear
scaling :math:`\bar{\gamma}_{N_q}(t) \sim A(t) N_q + B(t)` with
:math:`(\bar{\gamma}_3(t) - B(t))/A(t) \approx 3` (Goto Eqs. 27--29).

Method
------

- **Built-in cirten capabilities:** Bosonic waveguide sites use
  :meth:`~cirten.Site.boson` (:math:`d = 13`) and qubits use :meth:`~cirten.Site.spin`
  (:math:`S = 1/2`), interleaved so each qubit sits adjacent to its waveguide node
  :math:`i_n`. :class:`~cirten.MPOBuilder` assembles local energies
  (:meth:`~cirten.MPOBuilder.add_local`) and the combined waveguide--qubit bilinear
  coupling matrix (:meth:`~cirten.MPOBuilder.add_bilinear`) with ``build(compress=False)``,
  preserving an exact upper-triangular automaton matrix product operator (MPO) of bond
  dimension :math:`D = 3` for all :math:`N_q \in \{1, 2, 3\}`. Ground states use fast
  1-site 3S :func:`~cirten.dmrg`; the :math:`\pi`-pulse uses
  :meth:`~cirten.MPOBuilder.add_string` and :meth:`~cirten.MPO.apply`; real-time
  evolution uses :func:`~cirten.tdvp` (backed by ``cirten``'s pure-NumPy identity- and
  sparsity-aware symmetric 2nd-order 1-site projector-splitting integrator) with
  ``energy_shift=gs.energy_shifted`` and Heisenberg observables
  :math:`\hat{Z}_n`, :math:`g\hat{Y}_n(\hat{a}_{i_n}^\dagger + \hat{a}_{i_n})`. Real-space
  occupation profiles :math:`\Delta n_i(t) = \langle \hat{n}_i(t) \rangle - \langle \hat{n}_i(0) \rangle`
  are evaluated every :math:`\Delta t_{\mathrm{snap}} = 2.0 / \omega_q` via
  :func:`~cirten.expectation`. Small-system validation uses :func:`~cirten.exact_diag`,
  and bare dispersion checks use :func:`~cirten.tangent_excitations`.
- **Benchmark-side setup:** Exact Bogoliubov analytical ground energy and sorted
  multi-boson excitation spectrum :math:`\{\omega_1, \omega_2, 2\omega_1\}`, exact
  Fermi's-Golden-Rule decay rate
  :math:`\gamma_{\mathrm{FGR}}/\omega_q = 2\sqrt{2}(g/\omega_q)^2 / \cos(k_q\Delta x/2) = 1.390 \times 10^{-2}`,
  dense ``scipy.linalg.expm`` time evolution on the :math:`N = 3, d = 5` (:math:`\dim = 250`)
  chain, and vector-PDF reference points extracted from Goto (arXiv:2505.19424v2)
  Figs. 4(a--b) and 6(a--b) via ``pdftocairo -svg`` linearly calibrated to major axis ticks.

Results and Verification
------------------------

.. figure:: _figures/goto2025_waveguide_qed_results.svg
   :width: 98%
   :align: center

   Real-space waveguide QED and collective Dicke superradiance vs. Goto (2025)
   (open dark squares). **(a)** Signed real-space waveguide occupation shift
   :math:`\Delta n_i(t) = \langle \hat{n}_i(t) \rangle - \langle \hat{n}_i(0) \rangle`
   for :math:`N_q = 1, N = 200, \chi = 32`: the emitted photon perturbation propagates
   ballistically along the exact light cone :math:`i(t) = 100 \pm \omega t` (dashed lines),
   reflects from the grounded ends at :math:`t = 5\pi` into :math:`\lambda_q/2 = 20`-site
   standing-wave fringes, and refocuses onto the qubit at :math:`t_r = 10\pi`.
   **(b)** Single-qubit population :math:`P_1(t)` (Goto Fig. 4a): ``cirten`` TDVP matches
   all ten reference timestamps to :math:`\le 0.0095` across both emission and revival
   (revival minimum at :math:`t = 31.7` vs. :math:`10\pi = 31.42$).
   **(c)** Non-Markovian decay rate :math:`\gamma_1(t)/\omega_q` (Goto Fig. 4b): matches
   early oscillations around analytical FGR (:math:`1.390 \times 10^{-2}`), plateau mean
   :math:`\bar{\gamma}_1[10, 20] = 1.355 \times 10^{-2}` vs. Goto's :math:`1.358 \times 10^{-2}`
   (:math:`0.18\%`), and the negative revival dip.
   **(d)** Collective Dicke superradiance for :math:`N_q = 1, 2, 3` (Goto Fig. 6a):
   ``cirten`` matches Goto within :math:`0.0011\text{--}0.0035`, tracks the analytical
   Markovian :math:`N_q = 2` curve Eq. (25) to :math:`0.0042`, and yields median rescaled
   :math:`N_q = 3` scaling :math:`3.13` vs. exact :math:`3`.

All four tiers pass (``passed: true``, wall time ``5544.58 s`` across 4 parallel
trajectories on Linux x86_64, with energy drift :math:`\le 2.17 \times 10^{-12}` and
norm drift :math:`\le 2.18 \times 10^{-14}` across all 300--400 step trajectories).

- **Exact :math:`N = 3` ED & ``expm`` oracle:** On the :math:`\dim = 250` chain
  (:math:`N = 3, d = 5, N_q = 1`), :func:`~cirten.dmrg` matches :func:`~cirten.exact_diag`
  to :math:`3.31 \times 10^{-14}`, and :func:`~cirten.tdvp` matches exact matrix
  exponential evolution over :math:`t \in [0, 2]` to :math:`1.57 \times 10^{-13}` on
  :math:`P_1(t)` and :math:`7.51 \times 10^{-13}` on :math:`\gamma_1(t)`
  (norm drift :math:`3.33 \times 10^{-15}`).
- **Bare Bogoliubov vacuum & linear dispersion:** At :math:`N = 200, d = 13, \chi = 32`,
  the Bogoliubov vacuum energy :math:`E_0 = -88.8489` matches exact Eq. (10)
  (:math:`-88.8812`) to :math:`3.64 \times 10^{-4}` relative error (the finite
  :math:`N_{\max} = 12` Fock cutoff shift analyzed in Goto Fig. 2). At :math:`N = 40`,
  :func:`~cirten.tangent_excitations` recovers the lowest three multi-boson excitations
  :math:`[0.4937, 0.9767, 1.0043]` vs. exact :math:`[\omega_1, \omega_2, 2\omega_1] = [0.4877, 0.9747, 0.9754]`
  within :math:`0.21\%\text{--}2.97\%`.
- **Single-qubit emission, wavepacket, and revival (Goto Fig. 4):** At
  :math:`N = 200, d = 13, \chi = 32`, ``cirten`` reproduces all ten Goto Fig. 4(a)
  timestamps to :math:`\le 0.0095` (:math:`\le 0.0025` prior to revival), reproduces the
  non-Markovian decay-rate curve Fig. 4(b) to :math:`\le 2.33 \times 10^{-3}`, matches the
  plateau rate :math:`\bar{\gamma}_1[10, 20] = 1.355 \times 10^{-2}` to Goto's
  :math:`1.358 \times 10^{-2}` (:math:`0.18\%`; analytical FGR :math:`1.390 \times 10^{-2}`),
  and locates the boundary revival minimum at :math:`t = 31.7` vs. exact
  :math:`10\pi = 31.42`. Comparing :math:`\chi = 24 \to 32` confirms the pre-revival
  emission plateau is already converged to :math:`0.41\%`
  (:math:`1.361 \times 10^{-2}` vs. :math:`1.355 \times 10^{-2}`), while the reflected
  wavepacket collision past :math:`t > 30` requires :math:`\chi \ge 32` to capture the full
  revival amplitude (consistent with the entanglement jump in Goto Fig. 8a).
- **Collective Dicke superradiance (Goto Fig. 6):** Placing :math:`N_q = 1, 2, 3` qubits at
  adjacent central nodes (:math:`\chi = 32, 40, 48`, exact MPO :math:`D = 3`) yields
  strictly monotonic superradiant acceleration across :math:`t \in [0, 30]`:
  :math:`\bar{\gamma}_{N_q}[10, 20] / \omega_q = 1.355, 1.589, 1.841 \times 10^{-2}`,
  matching Goto Fig. 6(a) to :math:`0.0025, 0.0011, 0.0035`, matching the exact Markovian
  :math:`N_q = 2` expression Eq. (25) to :math:`0.0042`, and collapsing onto Goto Eqs.
  (27--29) with median rescaled :math:`N_q = 3` value :math:`3.13` (exact :math:`3.0`).

.. list-table:: Verified metrics from ``benchmarks/results/bench_2f_goto2025_waveguide_qed.json`` (``5544.58 s``, 4 workers, exact MPO :math:`D = 3`).
   :header-rows: 1
   :widths: 24 20 30 26

   * - Tier / Trajectory
     - Scale
     - ``cirten`` Result
     - Reference / Certificate
   * - ED & ``expm`` oracle
     - :math:`N = 3, d = 5, N_q = 1` (:math:`\dim = 250`)
     - :math:`E_0`, :math:`P_1(t)`, :math:`\gamma_1(t)` (:math:`t \le 2`)
     - Err.: :math:`3.3\times 10^{-14}`, :math:`1.6\times 10^{-13}`, :math:`7.5\times 10^{-13}`
   * - Bare Bogoliubov vacuum
     - :math:`N = 200, d = 13, \chi = 32`
     - :math:`E_0 = -88.8489` (QEA :math:`N = 40`: :math:`0.4937, 0.9767, 1.0043`)
     - Exact :math:`-88.8812` (:math:`3.6\times 10^{-4}` rel.); QEA vs. :math:`[\omega_1, \omega_2, 2\omega_1]`: :math:`0.21\%\text{--}2.97\%`
   * - Fig. 4 single qubit
     - :math:`N = 200, N_q = 1, \chi = 32, t \le 40`
     - :math:`\bar{\gamma}_1[10,20] = 1.355\times 10^{-2}`, :math:`t_r = 31.7`
     - Vs. Fig. 4(a): :math:`\le 0.0095`; vs. Goto :math:`1.358\times 10^{-2}` (:math:`0.18\%`); :math:`|\Delta E| = 8.7\times 10^{-13}`
   * - Fig. 6 :math:`N_q = 2` superrad.
     - :math:`N = 200, N_q = 2, \chi = 40, t \le 30`
     - :math:`\bar{P}_2(30) = 0.62770`, :math:`\bar{\gamma}_2[10,20] = 1.589\times 10^{-2}`
     - Vs. Fig. 6(a): :math:`\le 0.0011`; vs. Markov Eq. (25): :math:`0.0042`; :math:`|\Delta E| = 1.04\times 10^{-12}`
   * - Fig. 6 :math:`N_q = 3` superrad.
     - :math:`N = 200, N_q = 3, \chi = 48, t \le 30`
     - :math:`\bar{P}_3(30) = 0.58108`, :math:`\bar{\gamma}_3[10,20] = 1.841\times 10^{-2}`
     - Vs. Fig. 6(a): :math:`\le 0.0035`; rescaled Eq. (27): :math:`3.13` (exact :math:`3`); :math:`|\Delta E| = 1.1\times 10^{-13}`

.. raw:: html

   <details class="cirten-params">
   <summary>Model, reference-extraction, and solver parameters (Appendix)</summary>

.. list-table:: Circuit parameters, vector-PDF extraction provenance, and solver settings in ``bench_2f_goto2025_waveguide_qed.py``.
   :header-rows: 1
   :widths: 24 76

   * - Category
     - Setting
   * - Waveguide & qubit parameters
     - :math:`\omega_q = 1.0`, :math:`\omega = 40\omega_q / (2\pi) = 6.3662`, :math:`g = 0.07\omega_q`, :math:`N = 200` waveguide sites (:math:`d = 13`, :math:`N_{\max} = 12`), :math:`N_q \in \{1, 2, 3\}` qubits coupled to 0-based nodes ``[99]``, ``[99, 100]``, ``[99, 100, 101]``; ``MPOBuilder.build(compress=False)`` keeps exact upper-triangular :math:`D = 3`
   * - Vector-PDF reference extraction
     - Goto (arXiv:2505.19424v2) Figs. 4(a--b) and 6(a--b) parsed from ``pdftocairo -svg`` polyline paths, linearly calibrated to major axis ticks (calibration residuals :math:`\le 7.0 \times 10^{-5}` on time, :math:`\le 1.3 \times 10^{-5}` on population, :math:`\le 4.1 \times 10^{-7}` on decay rate)
   * - Ground-state DMRG & :math:`\pi`-pulse
     - 1-site 3S :func:`~cirten.dmrg` (``svd_min=1e-10``, ``max_sweeps=14``, ``tol_energy=1e-8``, ``tol_entropy=1e-5``) at ``max_bond_dim`` :math:`\in \{24, 32, 40, 48\}`; local :math:`\pi`-pulse :math:`\prod_n (-i\hat{Y}_n)` applied via :meth:`~cirten.MPO.apply`
   * - Real-time TDVP & wavepacket
     - :func:`~cirten.tdvp` (``dt=0.1``, ``two_site_warmup_steps=0``, ``energy_scale=1.0``, ``energy_shift=gs.energy_shifted``) to :math:`t_{\max} = 40` (:math:`N_q = 1`) and :math:`t_{\max} = 30` (:math:`N_q = 2, 3`); real-space :math:`\Delta n_i(t)` snapshots recorded every :math:`\Delta t = 2.0` on ``fig4_Nq1_chi32``
   * - Runtime environment
     - Wall time ``5544.58 s`` across 4 single-threaded workers on Linux x86_64 (Intel AVX-512)

.. raw:: html

   </details>

References
----------

- S. Goto, *Matrix-product-state approach for qubits-waveguide systems in real space*,
  arXiv:2505.19424v2 (2025/2026).
- M. Gross and S. Haroche, *Superradiance: An essay on the theory of collective
  spontaneous emission*, Phys. Rep. **93**, 301--396 (1982).
- R. H. Dicke, *Coherence in Spontaneous Radiation Processes*, Phys. Rev. **93**,
  99--110 (1954).
- J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken, and F. Verstraete, *Unifying
  time evolution and optimization with matrix product states*, Phys. Rev. B **94**,
  165116 (2016).
- Benchmark script: ``benchmarks/bench_2f_goto2025_waveguide_qed.py`` (verified JSON:
  ``benchmarks/results/bench_2f_goto2025_waveguide_qed.json``).
