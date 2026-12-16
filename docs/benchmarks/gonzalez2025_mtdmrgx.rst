Multi-Target DMRG-X for Resonant Transmon--Coupler Arrays
=========================================================

Motivation
----------

Two-qubit gates on tunable-coupler transmon processors bring a target qubit pair into
resonance while neighboring qubits occupy arbitrary computational states. Calibrating
these gates requires both the resonant avoided-crossing exchange coupling :math:`g`
(splitting :math:`2g`) and the residual :math:`ZZ` crosstalk :math:`\zeta` conditioned on
aggressor occupancy :math:`n_{\mathrm{exc}} \in \{0, 1, 2\}` across aggressor--target
detuning :math:`\Delta = (\omega_a - \omega_t) / 2\pi` (González-García *et al.*,
arXiv:2506.24109).

In an 11-site transmon--coupler array (:math:`\dim = 995{,}328 \approx 10^6`), these
target states lie deep in the interior spectrum, beyond ground-state density matrix
renormalization group (DMRG). Furthermore, resonant pairs hybridize strongly into
symmetric and antisymmetric superpositions :math:`(|10\rangle \pm |01\rangle)/\sqrt{2}`
(and four-state doubly resonant manifolds) sharing support over the same bare
configurations. Multi-target excited-state DMRG (MTDMRG-X) targets the entire resonant
manifold jointly in one shared multi-target matrix product state (MTMPS) basis with
cluster-aware Refined Ritz extraction and subspace Rayleigh--Ritz polishing, resolving all
hybridized levels orthogonally in a single pass without branch switching.

System and Hamiltonian
----------------------

**Scope relative to arXiv:2506.24109 (directly matched vs. 1D-adapted).** A full audit of
arXiv:2506.24109 (Sec. V A--C, Figs. 4--6 and 13, Appendices D--E) shows that the 2D
Hamiltonian parameters used in Figs. 5 and 6 cannot be reconstructed verbatim: no
numerical values are reported for the capacitive coupling efficiencies :math:`k_{ij}` or
strengths :math:`g_{ij}` (Fig. 4a, p. 7 depicts intended and diagonal stray couplings only
qualitatively via line transparency), for the qubit or coupler anharmonicities
:math:`\eta_q, \eta_c` (Sec. V A, Eq. 16; Appendix D 1), or for the Fig. 6 bare qubit and
ON/OFF coupler frequencies (while Fig. 13, p. 17 shows the 25 random Sec. V C 1 qubit
frequencies only as a continuous blue colormap with unlabelled black coupler squares).
Accordingly, this benchmark directly matches every explicitly reported specification of
arXiv:2506.24109 — the Kerr transmon plus capacitive bilinear Hamiltonian (Eqs. 16--19 and
D11), local Hilbert dimensions :math:`d_q = 4` and :math:`d_c = 3` (Appendix E, p. 17),
multi-target bond-dimension scaling :math:`\chi = \chi_{\mathrm{state}} \times |S|`
(Appendix E), Table II resonant target subspaces, exchange and :math:`ZZ` definitions
(Eqs. 22--23), and the aggressor--target detuning window across
:math:`\Delta \in [-280, +280]\ \mathrm{MHz}` (cf. Fig. 6b--c) — on a 1D-adapted
interleaved transmon--coupler chain, and compares the resulting resonance peak scales and
distance-decay ratios against values digitized from Figs. 5b and 6b--c.

Following Eqs. 16--19 and D11 of arXiv:2506.24109, we model an interleaved chain of
:math:`N_q` transmons and :math:`N_c = N_q - 1` tunable couplers,
:math:`Q_0 - C_0 - Q_1 - \cdots - Q_{N_q - 1}` (:math:`L = 2N_q - 1` sites):

.. math::

   H = \sum_{k=0}^{L-1} \left[\omega_k \hat{n}_k - \frac{\eta_k}{2} \hat{n}_k(\hat{n}_k - 1)\right]
     + \sum_{q=0}^{N_q - 2} \left[g_{qc}\bigl(\hat{x}_{2q}\hat{x}_{2q+1} + \hat{x}_{2q+1}\hat{x}_{2q+2}\bigr)
     + g_{qq}\,\hat{x}_{2q}\hat{x}_{2q+2}\right],

where :math:`\hat{n}_k = \hat{a}_k^\dagger \hat{a}_k`,
:math:`\hat{x}_k = \hat{a}_k + \hat{a}_k^\dagger`, :math:`\eta_k` is the site
anharmonicity, :math:`g_{qc}` is the nearest-neighbor qubit--coupler coupling, and
:math:`g_{qq}` is the direct next-nearest-neighbor qubit--qubit coupling. Active
intra-pair couplers are biased ON while idle inter-pair couplers remain detuned (full
frequencies and couplings in the Appendix below).

On the 11-site chain, the resonant aggressor pair is fixed at :math:`(Q_0, Q_1)` with bare
frequency :math:`\omega_a = \omega_t + 2\pi\Delta`, and the pair-separation distance
:math:`d \in \{1, 2, 3\}` matches the intervening-qubit hop count of Fig. 6a in
arXiv:2506.24109:

- :math:`d = 1`: target pair :math:`(Q_2, Q_3)` (0 intervening idle qubits, 1 idle coupler :math:`C_1`),
- :math:`d = 2`: target pair :math:`(Q_3, Q_4)` (1 intervening idle qubit :math:`Q_2`, 2 idle couplers :math:`C_1, C_2`),
- :math:`d = 3`: target pair :math:`(Q_4, Q_5)` (2 intervening idle qubits :math:`Q_2, Q_3`, 3 idle couplers :math:`C_1, C_2, C_3`).

For aggressor occupancy :math:`n_{\mathrm{exc}} \in \{0, 2\}` (:math:`|00\rangle` or
:math:`|11\rangle`), the dressed target levels :math:`E_{00}^{(n_{\mathrm{exc}})}`,
:math:`E_{1,-}^{(n_{\mathrm{exc}})} < E_{1,+}^{(n_{\mathrm{exc}})}`, and
:math:`E_{11}^{(n_{\mathrm{exc}})}` define (Eqs. 22--23):

.. math::

   g(n_{\mathrm{exc}}) = \frac{E_{1,+}^{(n_{\mathrm{exc}})} - E_{1,-}^{(n_{\mathrm{exc}})}}{2}, \qquad
   \zeta(n_{\mathrm{exc}}) = E_{11}^{(n_{\mathrm{exc}})}
     - \bigl(E_{1,-}^{(n_{\mathrm{exc}})} + E_{1,+}^{(n_{\mathrm{exc}})}\bigr) + E_{00}^{(n_{\mathrm{exc}})},

with spectator shifts :math:`\Delta g = |g(2) - g(0)|` and
:math:`\Delta\zeta = |\zeta(2) - \zeta(0)|`, alongside the 4-state doubly resonant
manifold :math:`\{(1,0,1,0), (0,1,1,0), (1,0,0,1), (0,1,0,1)\}` from Table II.

.. figure:: _figures/gonzalez2025_mtdmrgx_schematic.svg
   :width: 88%
   :align: center

   Interleaved 11-site transmon--coupler chain (6 transmons with :math:`d_q = 4`, 5
   couplers with :math:`d_c = 3`; :math:`\dim = 995{,}328 \approx 10^6`) with fixed
   resonant aggressor pair :math:`(Q_0, Q_1)`, resonant target gate pair positioned at
   hop separations :math:`d = 1` :math:`(Q_2, Q_3)`, :math:`d = 2` :math:`(Q_3, Q_4)`, or
   :math:`d = 3` :math:`(Q_4, Q_5)`, qubit--coupler links :math:`g_{qc}`, and direct
   qubit--qubit couplings :math:`g_{qq}`.

Method
------

- **Built-in cirten capabilities:** :class:`~cirten.Site` and :class:`~cirten.MPOBuilder`
  (:meth:`~cirten.MPOBuilder.add_local`, :meth:`~cirten.MPOBuilder.add_bilinear`) assemble
  the exact chain matrix product operator (:class:`~cirten.MPO`). :func:`~cirten.dmrg`
  with ``targets=[...]`` executes 2-site MTDMRG-X in a shared MTMPS basis using
  cluster-aware Refined Ritz interior extraction, one-to-one Hungarian overlap matching,
  and final subspace Rayleigh--Ritz polishing, returning a variance-monitored
  :class:`~cirten.StateResult` (:math:`m = 1`) or :class:`~cirten.SpectrumResult`
  (:math:`m = 2, 4`). :func:`~cirten.exact_diag` solves the full 7-site
  :class:`~cirten.MPO` (:math:`\dim = 648`) for exact-diagonalization (ED) verification,
  and :func:`~cirten.bare_overlaps` identifies each hybridized 1-, 2-, and 4-state
  subspace in the ED spectrum.
- **Benchmark-side setup:** Truncated anharmonic-oscillator Fock matrices
  (:math:`\hat{n}, \hat{x}, h_{\mathrm{loc}}`), even-site bare-state embedding (couplers
  in :math:`|0\rangle`), distance-dependent chain layouts for :math:`d \in \{1, 2, 3\}`,
  extraction of :math:`g`, :math:`\zeta`, :math:`\Delta g`, and :math:`\Delta\zeta`, and
  ``ProcessPoolExecutor`` parallelization across detuning points and bond budgets. For an
  :math:`m`-state target manifold (:math:`m \in \{1, 2, 4\}`), the script sets the total
  MTMPS bond budget to ``max_bond_dim = max(6, m * chi_per_state)`` (per-state budget
  :math:`\chi_{\mathrm{state}}`, denoted :math:`\chi` in tables and plots).

Results and Verification
------------------------

All automated checks pass (``passed: true``, wall time ``148.76 s`` on 4 worker processes).

- **7-site ED oracle and 12-point detuning sweep** (:math:`d_q = 3, d_c = 2`,
  :math:`\dim = 648`): At baseline detuning :math:`\Delta = +20\ \mathrm{MHz}`, 4-target
  MTDMRG-X reproduces all four doubly resonant levels (:math:`10.3869` to
  :math:`10.3979\ \mathrm{GHz}`) to :math:`1.42 \times 10^{-14}\ \mathrm{GHz}`, matches
  :math:`g(0) = 3.012300\ \mathrm{MHz}` to :math:`1.07 \times 10^{-11}\ \mathrm{MHz}` and
  :math:`\zeta(0) = 0.456995\ \mathrm{MHz}` to :math:`8.89 \times 10^{-12}\ \mathrm{MHz}`,
  and reproduces :math:`\Delta g = 136.655\ \mathrm{kHz}` to
  :math:`4.44 \times 10^{-9}\ \mathrm{kHz}` and
  :math:`\Delta\zeta = 0.5350\ \mathrm{kHz}` to
  :math:`6.51 \times 10^{-12}\ \mathrm{kHz}`
  (:math:`\max\mathrm{Var}(H) = 3.41 \times 10^{-13}\ \mathrm{GHz}^2`). Across all 12
  detuning points :math:`\Delta \in [-280, +280]\ \mathrm{MHz}`, MTDMRG-X matches exact
  diagonalization to :math:`\le 2.13 \times 10^{-14}\ \mathrm{GHz}` on the 4-state
  manifold, :math:`\le 7.11 \times 10^{-9}\ \mathrm{kHz}` on :math:`\Delta g`, and
  :math:`\le 2.59 \times 10^{-7}\ \mathrm{kHz}` on :math:`\Delta\zeta`
  (:math:`\max\mathrm{Var}(H) = 1.57 \times 10^{-11}\ \mathrm{GHz}^2`).
- **Monotonic 11-site bond-dimension convergence** (:math:`d = 1`,
  :math:`\Delta = +20\ \mathrm{MHz}`, :math:`\dim = 995{,}328`): Increasing
  ``chi_per_state`` across :math:`\{6, 8, 12, 16\}` drives :math:`\max\mathrm{Var}(H)`
  down monotonically by over five orders of magnitude, from
  :math:`4.13 \times 10^{-6}` to :math:`1.58 \times 10^{-11}\ \mathrm{GHz}^2`. Between
  :math:`\chi = 12` and :math:`\chi = 16`, :math:`g(0)` agrees to ``0.0 MHz``,
  :math:`\zeta(0)` to :math:`5.33 \times 10^{-12}\ \mathrm{MHz}`, :math:`\Delta g` to
  :math:`8.88 \times 10^{-9}\ \mathrm{kHz}`, and :math:`\Delta\zeta` to
  :math:`9.03 \times 10^{-5}\ \mathrm{kHz}` (:math:`0.09\ \mathrm{Hz}`).
- **11-site distance scaling** (:math:`\Delta = +20\ \mathrm{MHz}`, :math:`\chi = 16`):
  Moving from :math:`d = 1` (:math:`Q_2, Q_3`) to :math:`d = 2` (:math:`Q_3, Q_4`, one
  intervening idle qubit) suppresses :math:`\Delta g` by :math:`7.9 \times 10^3`
  (:math:`15.52\ \mathrm{kHz} \to 1.97 \times 10^{-3}\ \mathrm{kHz}`) and
  :math:`\Delta\zeta` by :math:`6.9 \times 10^3`
  (:math:`0.305\ \mathrm{kHz} \to 4.43 \times 10^{-5}\ \mathrm{kHz}`), cleanly resolved
  well above the numerical floor (:math:`\max\mathrm{Var}(H) = 2.18 \times 10^{-11}\ \mathrm{GHz}^2`).
  At :math:`d = 3` (:math:`Q_4, Q_5`, two intervening idle qubits), both shifts drop to
  the double-precision floor (:math:`6.66 \times 10^{-9}\ \mathrm{kHz}` and
  :math:`7.77 \times 10^{-8}\ \mathrm{kHz}`,
  :math:`\max\mathrm{Var}(H) = 1.28 \times 10^{-13}\ \mathrm{GHz}^2`).
- **11-site detuning sweep across resonance** (:math:`\Delta \in [-280, +280]\ \mathrm{MHz}`,
  :math:`\chi = 12`): Across all 24 :math:`(d, \Delta)` evaluations
  (:math:`\max\mathrm{Var}(H) = 3.05 \times 10^{-9}\ \mathrm{GHz}^2`, matching the
  :math:`10^{-10}\text{--}10^{-8}\ \mathrm{GHz}^2` regime reported in Appendix E of
  arXiv:2506.24109), :math:`d = 2` sits :math:`2.5 \times 10^3` to :math:`4.1 \times 10^4`
  times below :math:`d = 1` at every detuning. Both distances resolve the central
  avoided-crossing peak near :math:`\Delta = 0` (:math:`\Delta = \pm 15\ \mathrm{MHz}`)
  and the two-excitation anharmonicity resonances near
  :math:`\Delta = \pm\eta_q = \pm 220\ \mathrm{MHz}` (sampled at :math:`\pm 240\ \mathrm{MHz}`),
  reaching peak shifts of :math:`\Delta g = 78.40\ \mathrm{kHz}`,
  :math:`\Delta\zeta = 12.26\ \mathrm{kHz}` at :math:`d = 1` and
  :math:`\Delta g = 1.08 \times 10^{-2}\ \mathrm{kHz}`,
  :math:`\Delta\zeta = 1.85 \times 10^{-3}\ \mathrm{kHz}` at :math:`d = 2`. These peak
  scales and :math:`\sim 4`-decade :math:`d = 1 \to d = 2` separation closely mirror the
  digitized 2D Fig. 6b--c scales of arXiv:2506.24109 (:math:`d = 1` peaks
  :math:`44.8\ \mathrm{kHz}` and :math:`25.3\ \mathrm{kHz}`; :math:`d = 2` peaks
  :math:`1.95 \times 10^{-2}\ \mathrm{kHz}` and :math:`1.40 \times 10^{-3}\ \mathrm{kHz}`).

.. figure:: _figures/gonzalez2025_mtdmrgx_results.svg
   :width: 95%
   :align: center

   Verified MTDMRG-X benchmarks from ``benchmarks/results/bench_2d_gonzalez2025_mtdmrgx.json``:
   7-site exact-diagonalization verification across the doubly resonant manifold and
   detuning sweep, 11-site spectator shifts :math:`\Delta g` and :math:`\Delta\zeta` across
   :math:`\Delta = (\omega_a - \omega_t)/2\pi \in [-280, +280]\ \mathrm{MHz}` for
   :math:`d = 1` versus :math:`d = 2`, and monotonic ``max_bond_dim`` convergence.

.. list-table:: Monotonic 11-site ``max_bond_dim`` convergence (:math:`d = 1`, :math:`\Delta = +20\ \mathrm{MHz}`) and distance scaling (:math:`\chi = 16`) from ``benchmarks/results/bench_2d_gonzalez2025_mtdmrgx.json``.
   :header-rows: 1
   :widths: 24 14 14 16 16 16

   * - 11-site run (per-state :math:`\chi`)
     - :math:`g(0)` (MHz)
     - :math:`\zeta(0)` (MHz)
     - :math:`\Delta g` (kHz)
     - :math:`\Delta\zeta` (kHz)
     - Max :math:`\mathrm{Var}(H)` (:math:`\mathrm{GHz}^2`)
   * - :math:`d = 1,\ \chi = 6`
     - ``2.082534``
     - ``-0.098127``
     - ``15.519363``
     - ``0.306921``
     - :math:`4.13 \times 10^{-6}`
   * - :math:`d = 1,\ \chi = 8`
     - ``2.082534``
     - ``-0.098296``
     - ``15.519478``
     - ``0.305187``
     - :math:`8.88 \times 10^{-9}`
   * - :math:`d = 1,\ \chi = 12`
     - ``2.082534``
     - ``-0.098296``
     - ``15.519478``
     - ``0.304828``
     - :math:`6.14 \times 10^{-11}`
   * - :math:`d = 1,\ \chi = 16`
     - ``2.082534``
     - ``-0.098296``
     - ``15.519478``
     - ``0.304918``
     - :math:`1.58 \times 10^{-11}`
   * - :math:`d = 2,\ \chi = 16`
     - ``2.086774``
     - ``-0.106948``
     - :math:`1.97 \times 10^{-3}`
     - :math:`4.43 \times 10^{-5}`
     - :math:`2.18 \times 10^{-11}`
   * - :math:`d = 3,\ \chi = 16`
     - ``2.765231``
     - ``-0.107760``
     - :math:`6.66 \times 10^{-9}` (floor)
     - :math:`7.77 \times 10^{-8}` (floor)
     - :math:`1.28 \times 10^{-13}`

.. list-table:: 11-site detuning-sweep peak scales (:math:`\Delta \in [-280, +280]\ \mathrm{MHz}`, :math:`\chi = 12`) versus digitized 2D Fig. 6b--c reference scales of arXiv:2506.24109 (:math:`\Delta \in [-320, +320]\ \mathrm{MHz}`).
   :header-rows: 1
   :widths: 24 19 19 19 19

   * - Quantity
     - 1D chain :math:`d = 1`
     - 2D Fig. 6 :math:`d = 1`
     - 1D chain :math:`d = 2`
     - 2D Fig. 6 :math:`d = 2`
   * - Peak :math:`\Delta g` (kHz)
     - ``78.40`` (:math:`-240\ \mathrm{MHz}`)
     - ``44.8`` (:math:`+228\ \mathrm{MHz}`)
     - :math:`1.08 \times 10^{-2}` (:math:`+240\ \mathrm{MHz}`)
     - :math:`1.95 \times 10^{-2}` (:math:`+318\ \mathrm{MHz}`)
   * - Near-:math:`\Delta=0` :math:`\Delta g` (kHz)
     - ``22.69--40.04`` (:math:`\pm 15\ \mathrm{MHz}`)
     - ``0.66--15.8`` (p10--p90)
     - :math:`2.69\text{--}2.98 \times 10^{-3}`
     - :math:`2.0 \times 10^{-6}\text{--}2.2 \times 10^{-4}`
   * - Peak :math:`\Delta\zeta` (kHz)
     - ``12.26`` (:math:`+240\ \mathrm{MHz}`)
     - ``25.3`` (:math:`+190\ \mathrm{MHz}`)
     - :math:`1.85 \times 10^{-3}` (:math:`+240\ \mathrm{MHz}`)
     - :math:`1.40 \times 10^{-3}` (:math:`+317\ \mathrm{MHz}`)
   * - Near-:math:`\Delta=0` :math:`\Delta\zeta` (kHz)
     - ``0.322--0.457`` (:math:`\pm 15\ \mathrm{MHz}`)
     - ``0.82--16.0`` (p10--p90)
     - :math:`5.21\text{--}7.29 \times 10^{-5}`
     - :math:`7.4 \times 10^{-6}\text{--}6.8 \times 10^{-5}`

.. raw:: html

   <details class="cirten-params">
   <summary>Model, solver, and digitized reference parameters (Appendix)</summary>

.. list-table:: Circuit parameters, solver settings, and digitized reference scales in ``bench_2d_gonzalez2025_mtdmrgx.py``.
   :header-rows: 1
   :widths: 24 76

   * - Category
     - Setting
   * - Shared 1D chain parameters
     - :math:`\eta_q = 0.22\ \mathrm{GHz}`, :math:`\eta_c = 0.25\ \mathrm{GHz}`, :math:`g_{qc} = 0.085\ \mathrm{GHz}`, :math:`g_{qq} = 0.008\ \mathrm{GHz}`; resonant target pair :math:`\omega_t = 5.20\ \mathrm{GHz}`, baseline aggressor pair :math:`\omega_a = 5.22\ \mathrm{GHz}` (:math:`\Delta = +20\ \mathrm{MHz}`), active intra-pair couplers ON at :math:`5.95\ \mathrm{GHz}`, idle inter-pair couplers at :math:`7.60\ \mathrm{GHz}`
   * - Off-resonant spectators
     - ``[5.63, 5.81]`` GHz on the 11-site chain; chosen instead of ``[5.75, 5.90]`` GHz to avoid an accidental 4-excitation bare degeneracy at :math:`20.8400\ \mathrm{GHz}` (:math:`3\omega_t - 3\eta_q + 5.90 = 20.8400 = 2\omega_a + 2\omega_t`)
   * - 7-site ED oracle & sweep
     - 4 qubits + 3 couplers (:math:`d_q = 3, d_c = 2`, :math:`\dim = 648`), qubits ``[w_a, w_a, 5.20, 5.20]`` GHz, couplers ``[5.95, 7.60, 5.95]`` GHz; ``exact_diag(n_states=648, dense_threshold=1024)`` vs. MTDMRG-X ``chi_per_state=16``, ``max_sweeps=16``, ``tol_energy=1e-10``, ``svd_min=1e-10`` at :math:`\Delta = +20\ \mathrm{MHz}` and all 12 detunings ``[-280, -240, -180, -100, -40, -15, 15, 40, 100, 180, 240, 280]`` MHz
   * - 11-site layouts (:math:`d = 1, 2, 3`)
     - 6 qubits + 5 couplers (:math:`d_q = 4, d_c = 3`, :math:`\dim = 995{,}328`), fixed aggressor :math:`(Q_0, Q_1)`: :math:`d = 1` target :math:`(Q_2, Q_3)` qubits ``[w_a, w_a, 5.20, 5.20, 5.63, 5.81]`` couplers ``[5.95, 7.60, 5.95, 7.60, 7.60]``; :math:`d = 2` target :math:`(Q_3, Q_4)` qubits ``[w_a, w_a, 5.63, 5.20, 5.20, 5.81]`` couplers ``[5.95, 7.60, 7.60, 5.95, 7.60]``; :math:`d = 3` target :math:`(Q_4, Q_5)` qubits ``[w_a, w_a, 5.63, 5.81, 5.20, 5.20]`` couplers ``[5.95, 7.60, 7.60, 7.60, 5.95]``
   * - 11-site MTDMRG-X budgets
     - Total MTMPS ``max_bond_dim = max(6, m * chi_per_state)`` for :math:`m \in \{1, 2, 4\}` targets, ``svd_min=1e-10``, ``tol_energy=1e-10``, ``max_sweeps=14``; :math:`d = 1` convergence sweep ``chi_per_state`` in ``{6, 8, 12, 16}``; distance scaling at ``chi_per_state=16``; 12-point detuning sweep (:math:`d = 1, 2`) at ``chi_per_state=12``
   * - Digitized Fig. 5b / Fig. 6 scales
     - Extracted from native 1874-DPI embedded PNGs of arXiv:2506.24109 and verified via visual overlay: Fig. 6b medians ``0.934, 4.14e-5, 7.1e-7`` kHz (:math:`d = 1, 2, 3`); Fig. 6c medians ``2.24, 4.88e-5, 1.01e-5`` kHz (note Fig. 6c plots kHz up to :math:`\sim 25\ \mathrm{kHz}`, whereas p. 10 text prints "10 MHz", an apparent unit typo); Fig. 5b :math:`\log_{10}[\varsigma(d)]` qubit mean decays from ``-2.30`` (:math:`d=1`) to ``-12.69`` (:math:`d=12`) while coupler mean stays delocalized at ``-2.59`` (:math:`d=1`), ``-0.81`` (:math:`d=2`), ``-1.95`` (:math:`d=6`), and ``-3.06`` (:math:`d=12`)

.. raw:: html

   </details>

References
----------

- S. González-García, A. Szasz, A. Pagano, D. Kafri, G. Vidal, and A. Di Paolo (Google
  Quantum AI), *Multi-Target Density Matrix Renormalization Group X algorithm and its
  application to circuit quantum electrodynamics*,
  `arXiv:2506.24109 <https://arxiv.org/abs/2506.24109>`_ (2025) — MTDMRG-X algorithm
  (Eqs. 9--13) and transmon--coupler array benchmarks (Eqs. 16--23, Sec. V C, Figs. 4--6,
  Fig. 13, Table II, Appendices D--E).
- Benchmark script: ``benchmarks/bench_2d_gonzalez2025_mtdmrgx.py`` (verified JSON:
  ``benchmarks/results/bench_2d_gonzalez2025_mtdmrgx.json``).
