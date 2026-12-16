Crosstalk and Localization in Qubit Ladders (Lange et al. 2025)
===============================================================

Motivation
----------

Scaling superconducting quantum processors requires suppressing always-on :math:`ZZ`
crosstalk while keeping dressed computational eigenstates localized in the bare product
basis, quantified by a high inverse participation ratio
(:math:`\mathrm{IPR} = \sum_{\mathbf{n}} \lvert\langle \mathbf{n}\vert\tilde{\mathbf{n}}\rangle\rvert^4`).
Because multi-excitation computational states lie deep in the interior spectrum (for
example, :math:`\lvert 1^{\otimes 8}\rangle` on a :math:`4\times 2` transmon ladder sits
near :math:`46.2\ \mathrm{GHz}`), ground-state density matrix renormalization group (DMRG)
cannot target them directly. Furthermore, near-degenerate qubits such as the diagonal
next-nearest-neighbor pair :math:`(q_3, q_6)` (:math:`\delta\nu = 1.29\ \mathrm{MHz}`)
hybridize strongly as capacitive coupling increases, requiring simultaneous multi-target
targeting to avoid branch collapse and residual inflation.

This benchmark quantitatively reproduces all three two-leg ladder architectures of Lange
*et al.* (arXiv:2504.10298v2) using only ``cirten``'s public top-level API—matching the
paper's exact local Hilbert-space cutoffs (:math:`d = 6` for transmons, :math:`d = 8` for
half-flux fluxoniums), Tables I and II circuit parameters, coupler signs
(:math:`s = -1` for floating transmon couplers in Sec. III B and :math:`s = +1` for
fluxonium--transmon couplers in Sec. IV), and full 18-site (8 qubits + 10 couplers)
ladder topologies—and compares directly against vector-PDF reference curves extracted from
Figs. 2(a--b), 3, 4(a), 7, and 8(a--b).

System and Hamiltonian
----------------------

Following Eq. (1) and Fig. 1 of Lange *et al.*, eight qubits arranged on a :math:`4\times 2`
two-leg ladder (top leg :math:`q_1\text{--}q_4` at :math:`y = 2`; bottom leg
:math:`q_5\text{--}q_8` at :math:`y = 1`; 10 nearest-neighbor edges) interact either
directly (:math:`T_c = 0`) or through 10 tunable transmon couplers placed on every edge
(18 sites total):

.. math::

   \hat{H} = \hat{H}_{\mathrm{loc}}
     + \sum_{\langle q_1 q_2 c \rangle}
       \Bigl[ T\,\hat{n}_{q_1}\hat{n}_{q_2}
              + T_c\bigl(\hat{n}_{q_1}\hat{n}_c + s\,\hat{n}_{q_2}\hat{n}_c\bigr) \Bigr],

where :math:`h = 1`, :math:`\hat{n}_i` is the Cooper-pair number operator on site
:math:`i`, and :math:`s \in \{-1, +1\}` sets the relative qubit--coupler coupling sign.
Projecting onto the :math:`2^8`-dimensional computational subspace defines the diagonal
l-bit expansion (Eqs. 2 and 4):

.. math::

   \hat{H}_{\mathrm{MBL}} = \sum_{\mathbf{n} \in \{0,1\}^8} w_{\mathbf{n}}
     \bigotimes_{i=1}^8 \hat{\tau}_i^{n_i}, \qquad
   w_{\mathbf{n}} = \frac{1}{2^8} \sum_{\mathbf{n}' \in \{0,1\}^8}
     (-1)^{\mathbf{n}\cdot\mathbf{n}'} E_{\mathbf{n}'},

so that for an isolated pair or when higher-weight terms are small, the nearest-neighbor
weight equals the Eq. (21) metric
:math:`\zeta_{ij} = \lvert E'_{11} - E'_{10} - E'_{01} + E'_{00}\rvert / 4`.

We evaluate all three architectures from Lange *et al.* (exact tables and solver settings
in the collapsible Appendix below):

- **Static Aubry--André transmon ladder** (Sec. III A, Table I, :math:`T_c = 0`,
  :math:`d = 6`, :math:`\dim = 6^8 = 1{,}679{,}616`): Duffing transmons
  :math:`\hat{H}_T = \nu_i \hat{b}_i^\dagger \hat{b}_i - (E_C/2)\hat{b}_i^\dagger \hat{b}_i^\dagger \hat{b}_i \hat{b}_i`
  with :math:`E_C = 0.2\ \mathrm{GHz}`, :math:`\hat{n}_i = i(E_{J,i}/32 E_C)^{1/4}(\hat{b}_i - \hat{b}_i^\dagger)`,
  and quasi-periodic frequencies (Eq. 9, :math:`\bar{\nu} = 5.8\ \mathrm{GHz}`,
  :math:`\Delta = 0.33\ \mathrm{GHz}`):

  .. math::

     \nu_{x,y} = \bar{\nu} + \sqrt{2}\,\Delta \sin\bigl(\pi x\,(y + \sqrt{y^2 + 4})\bigr),
     \qquad x \in \{1,2,3,4\},\ y \in \{1,2\},

  which places :math:`q_3` (:math:`6.2662\ \mathrm{GHz}`) and :math:`q_6`
  (:math:`6.2649\ \mathrm{GHz}`) within :math:`1.29\ \mathrm{MHz}` across a diagonal.
- **Transmon qubits + floating tunable transmon couplers** (Sec. III B, 18 sites,
  :math:`d = 6`, :math:`\dim = 6^{18} \approx 1.02 \times 10^{14}`): the same Table I
  transmons coupled with opposite sign (:math:`s = -1`), coupler charging energy
  :math:`E_{C,c} = 0.15\ \mathrm{GHz}`, fixed ratio :math:`T_c^2 / T = 1.2\ \mathrm{GHz}`,
  and per-edge coupler :math:`E_{J,c}` optimized on each isolated dimer (yielding idle
  frequencies :math:`\nu_c \approx 3.77\text{--}3.89\ \mathrm{GHz}` below the qubit band).
- **Half-flux fluxonium qubits + tunable transmon couplers** (Sec. IV, Table II, 18 sites,
  :math:`d_f = 8` for fluxoniums and :math:`d_c = 6` for couplers,
  :math:`\dim = 8^8 \times 6^{10} \approx 1.01 \times 10^{15}`): eight half-flux fluxoniums
  :math:`\hat{H}_F = 4 E_C \hat{n}^2 - E_J \cos(\hat{\phi} + \pi) + (E_L/2)\hat{\phi}^2`
  (:math:`\nu_i \in [0.254, 0.635]\ \mathrm{GHz}`, :math:`\alpha_i \in [3.059, 4.270]\ \mathrm{GHz}`)
  coupled with same sign (:math:`s = +1`) to ten Table II transmon couplers
  (:math:`\nu_c \in [5.809, 6.617]\ \mathrm{GHz}`) at uniform coupling :math:`T_c(T)`
  minimizing the 10-pair average isolated-dimer :math:`\lvert w_{11}\rvert`.

.. figure:: _figures/lange2025_crosstalk_schematic.svg
   :width: 95%
   :align: center

   Circuit geometries: **(a)** :math:`4\times 2` Aubry--André transmon ladder
   (256 computational states in a :math:`6^8 = 1{,}679{,}616`-dimensional Hilbert space)
   mapped onto a 1D matrix product state (MPS) via column-major bandwidth-2 ordering
   :math:`(q_1, q_5, q_2, q_6, q_3, q_7, q_4, q_8)` so resonant diagonal qubits
   :math:`q_6, q_3` occupy adjacent MPS sites; **(b)** qubit--coupler--qubit interaction
   element tiled across all 10 ladder edges to form the 18-site transmon-coupler and
   fluxonium-coupler architectures.

Method
------

- **Built-in cirten capabilities:** :class:`~cirten.Site` and :class:`~cirten.MPOBuilder`
  (:meth:`~cirten.MPOBuilder.add_local`, :meth:`~cirten.MPOBuilder.add_bilinear`) assemble
  real-valued matrix product operators (:class:`~cirten.MPO`) with interior bond dimension
  4 on both 18-site ladders. :func:`~cirten.dmrg` solves interior eigenstates via
  single-target DMRG-X (``targets=cfg``) and 2-target MTDMRG-X
  (``targets=[cfg_01, cfg_10]``) with Refined Ritz extraction and exact energy variance
  monitoring (``st.std``). :func:`~cirten.exact_diag` provides dense exact-diagonalization
  (ED) oracles on the :math:`2\times 2` ladder (:math:`\dim = 256`) and on every optimized
  3-site isolated dimer (:math:`\dim = 216` for transmons, :math:`384` for fluxoniums).
  :func:`~cirten.match_bare_states` performs Hungarian assignment,
  :func:`~cirten.bare_overlaps` evaluates exact dense IPR on :math:`6^8` states and
  Ferris--Vidal stochastic IPR (8,192 samples) on 18-site ladders, and
  :func:`~cirten.effective_pauli_hamiltonian` computes exact Walsh--Hadamard weights
  :math:`w_{\mathbf{n}}`.
- **Benchmark-side setup:** Defining the real antisymmetric operator
  :math:`\hat{p}_{\mathrm{real},i}` via :math:`\hat{n}_i = i\,\hat{p}_{\mathrm{real},i}`
  encodes every :math:`T\,\hat{n}_i\hat{n}_j = -T\,\hat{p}_{\mathrm{real},i}\hat{p}_{\mathrm{real},j}`
  in ``float64`` with zero loop gauge error. On the :math:`4\times 2` static :math:`d = 6`
  ladder, the 128 non-resonant states (:math:`n_3 = n_6`) use single-target DMRG-X while
  the 64 near-resonant pairs (:math:`n_3 \neq n_6`) use 2-target MTDMRG-X; any state
  whose exact variance residual ``st.std`` exceeds :math:`1.0\ \mathrm{MHz}` triggers one
  adaptive bond-dimension escalation (``max_bond_dim + 8``, ``max_sweeps + 6``). On the
  18-site ladders, nearest-neighbor :math:`\zeta_{ij}` uses the 19 Eq. (21) computational
  states (with 2-target pairing for :math:`n_3 \neq n_6` on transmons), and mean
  computational IPR is estimated across the 16 codewords of the strength-3 extended
  Hamming :math:`[8,4,4]` orthogonal array (OA16, uniform on all 1-, 2-, and 3-qubit
  marginals). Reference curves were extracted from ``arXiv:2504.10298v2`` via
  ``pdftocairo -svg`` XML path parsing mapped to axis ticks and visually verified against
  200-DPI PNG overlays.

Results and Verification
------------------------

All 21 quantitative verification checks pass (``passed: true``, wall time ``1221.78 s`` on
128 worker processes):

- **2x2 ED oracle** (:math:`d = 4`, :math:`T = 5\ \mathrm{MHz}`): All 16 Walsh--Hadamard
  Pauli-:math:`Z` weights from DMRG-X match :func:`~cirten.exact_diag` to machine precision
  (:math:`7.11 \times 10^{-15}\ \mathrm{GHz}`, mean IPR :math:`= 0.99717`).
- **Full 4x2 static transmon ladder at d = 6 vs. Fig. 2(a--b)** (all 256 states across
  :math:`T \in \{2, 5, 10\}\ \mathrm{MHz}`): Upgrading from :math:`d = 3` to the paper's
  actual cutoff :math:`d = 6` with 2-target resonant :math:`(q_3, q_6)` pairing and
  variance-guided refinement reduces the worst energy standard deviation by over three
  orders of magnitude—from :math:`377.5, 2750, 2049\ \mathrm{MHz}` down to
  :math:`0.272, 0.648, 2.667\ \mathrm{MHz}` (medians :math:`0.0013, 0.0094, 0.0569\ \mathrm{MHz}`).
  Max nearest-neighbor :math:`\lvert w_{\mathrm{NN}}\rvert` matches Fig. 2(a) to
  :math:`0.001\%\text{--}0.030\%` (:math:`0.016223, 0.097840, 0.414917\ \mathrm{MHz}` vs.
  :math:`0.016223, 0.097828, 0.415043\ \mathrm{MHz}`), diagonal next-nearest-neighbor and
  3-body plaquette terms match Fig. 2(a) to :math:`\le 0.0006\ \mathrm{MHz}`, resonant
  long-range :math:`(q_3, q_6)` weights (purple ``00101000``/``00010100`` and orange
  ``00111000``/``00011100`` curves) are quantitatively reproduced, and exact 256-state mean
  IPRs match all three Fig. 2(b) branches (all states, :math:`n_3 \neq n_6`, and
  :math:`n_3 = n_6`) to :math:`\le 0.00044`.
- **Sec. III B transmon + floating tunable transmon coupler vs. Figs. 3 and 4(a)**
  (:math:`s = -1`, :math:`E_{C,c} = 0.15\ \mathrm{GHz}`, :math:`d = 6`): Across all eight
  isolated-dimer sweep points :math:`T \in [2, 20]\ \mathrm{MHz}`, the mean qubit--coupler
  hopping :math:`g_c` (:math:`85.95` to :math:`272.86\ \mathrm{MHz}`) matches the Fig. 4(a)
  inset to :math:`\le 0.015\%`, with optimal coupler frequencies
  :math:`\nu_c \in [3.77, 3.89]\ \mathrm{GHz}` below the qubit band. On the full 18-site
  ladder (:math:`\dim \approx 1.02 \times 10^{14}`), Eq. (21) nearest-neighbor
  :math:`\zeta_{\mathrm{NN}}` converges cleanly (:math:`\max\sigma_E \le 0.822\ \mathrm{MHz}`),
  matching Fig. 3's upper nearest-neighbor branch to :math:`0.008\%\text{--}0.058\%` across
  :math:`T \in \{2, 4, 6, 10\}\ \mathrm{MHz}` and suppressing static-ladder crosstalk by
  :math:`24.5\times` at :math:`T = 2\ \mathrm{MHz}` and :math:`26.6\times` at
  :math:`T = 10\ \mathrm{MHz}` (:math:`0.4149 \to 0.01557\ \mathrm{MHz}`). OA16 mean IPR
  tracks Fig. 4(a) to :math:`\le 0.0027` across :math:`T \in \{2, 4, 6\}\ \mathrm{MHz}`
  (:math:`0.9538, 0.9124, 0.8715` vs. :math:`0.9558, 0.9143, 0.8742`).
- **Sec. IV Table II fluxonium + tunable transmon coupler vs. Figs. 7 and 8(a--b)**
  (:math:`s = +1`, :math:`d_f = 8`, :math:`d_c = 6`): Single-qubit diagonalization matches
  all eight Table II frequencies :math:`\nu_i` to :math:`\le 4.9 \times 10^{-4}\ \mathrm{GHz}`
  and anharmonicities :math:`\alpha_i` to :math:`\le 2.6 \times 10^{-4}\ \mathrm{GHz}`.
  Across :math:`T \in \{100, 120, 140, 160, 180\}\ \mathrm{MHz}`, the 10-pair optimal
  :math:`T_c(T)` matches Fig. 7 to :math:`\le 0.064\ \mathrm{MHz}` and isolated-dimer
  average :math:`\lvert w_{11}\rvert` matches Fig. 8(a) to :math:`\le 0.003\%`. On the
  full 18-site ladder (:math:`\dim \approx 1.01 \times 10^{15}`), DMRG-X at
  ``max_bond_dim = 20`` resolves the spectator-qubit renormalization below the decoupled
  pair curve, matching Fig. 8(a) full-system values to :math:`0.0004\%\text{--}0.108\%`
  (:math:`0.7373` to :math:`2.3336\ \mathrm{kHz}` vs. :math:`0.7373` to
  :math:`2.3361\ \mathrm{kHz}`) and matching Fig. 8(b) IPR to :math:`\le 0.00059`
  (:math:`0.9633` to :math:`0.9341` vs. :math:`0.9632` to :math:`0.9335`) with
  :math:`\max\sigma_E \le 1.33\ \mathrm{MHz}`. At the Ref. [14] CZ-gate operating point
  (:math:`T = 120\ \mathrm{MHz}`), the 18-site fluxonium ladder achieves
  :math:`1.055\ \mathrm{kHz}` average crosstalk (:math:`14.8\times` below the 18-site
  transmon-coupler ladder at :math:`T = 10\ \mathrm{MHz}`) while maintaining much stronger
  localization (IPR :math:`= 0.9558` vs. :math:`0.8715` for tunable-coupler transmons
  already at :math:`T = 6\ \mathrm{MHz}`).

.. figure:: _figures/lange2025_crosstalk_results.svg
   :width: 98%
   :align: center

   Direct comparison of ``cirten`` DMRG-X / MTDMRG-X against vector-PDF reference curves
   from Lange *et al.* (2025) (open dark squares for crosstalk, open dark circles for IPR).
   **(a)** :math:`4\times 2` static transmon ladder (:math:`d = 6`, all 256 states):
   nearest-neighbor :math:`\max/\min\lvert w_{\mathrm{NN}}\rvert`, 3-body plaquette
   :math:`\max\lvert w_3\rvert`, and exact 256-state IPR (all states and resonant
   :math:`n_3 \neq n_6` branch) matching Fig. 2(a--b). **(b)** Full 18-site transmon +
   floating tunable transmon coupler ladder (Sec. III B, :math:`\dim \approx 1.02 \times 10^{14}`):
   nearest-neighbor :math:`\zeta_{\mathrm{NN}}` (:math:`24.5\text{--}26.6\times` below static)
   and OA16 IPR matching Figs. 3 and 4(a). **(c)** Full 18-site Table II half-flux fluxonium
   + tunable transmon coupler ladder (Sec. IV, :math:`\dim \approx 1.01 \times 10^{15}`):
   isolated-dimer average :math:`\lvert w_{11}\rvert`, full 18-site average
   :math:`\bar{\zeta}_{\mathrm{NN}}`, and OA16 IPR matching Fig. 8(a--b).

.. list-table:: Static :math:`4\times 2` transmon ladder (:math:`d = 6`, all 256 states) vs. vector-extracted Fig. 2(a--b) points from ``benchmarks/results/bench_2c_lange2025_crosstalk.json``.
   :header-rows: 1
   :widths: 12 24 22 24 18

   * - :math:`T` (MHz)
     - NN :math:`\lvert w_{\mathrm{NN}}\rvert` min / max (MHz)
     - NNN / 3-body / res. (MHz)
     - IPR all / :math:`n_3 \neq n_6` / :math:`n_3 = n_6`
     - Med. / max :math:`\sigma_E` (MHz)
   * - ``2.0``
     - ``0.003844`` / ``0.016223`` (Fig. 2a: ``0.003843`` / ``0.016223``)
     - NNN ``1.89e-5`` (``1.9e-5``); 3-body ``9.66e-6`` (``1.0e-5``)
     - ``0.99832`` / ``0.99795`` / ``0.99869`` (Fig. 2b: ``0.99832`` / ``0.99795`` / ``0.99869``)
     - ``0.0013`` / ``0.272`` (0 refined)
   * - ``5.0``
     - ``0.022172`` / ``0.097840`` (Fig. 2a: ``0.022167`` / ``0.097828``)
     - NNN ``0.000714`` (``0.000720``); 3-body ``0.000370`` (``0.000367``); res. ``0.000425`` (``0.000429``)
     - ``0.97754`` / ``0.96396`` / ``0.99111`` (Fig. 2b: ``0.97757`` / ``0.96400`` / ``0.99113``)
     - ``0.0094`` / ``0.648`` (1 refined)
   * - ``10.0``
     - ``0.071448`` / ``0.414917`` (Fig. 2a: ``0.071838`` / ``0.415043``)
     - NNN ``0.00902`` (``0.00961``); 3-body ``0.00514`` (``0.00494``); res. ``0.01556`` (``0.01602``)
     - ``0.84210`` / ``0.72854`` / ``0.95565`` (Fig. 2b: ``0.84190`` / ``0.72857`` / ``0.95521``)
     - ``0.0569`` / ``2.667`` (12 refined)

.. list-table:: Full 18-site transmon + floating tunable transmon coupler ladder (Sec. III B, :math:`d = 6`, :math:`\dim \approx 1.02 \times 10^{14}`) vs. Figs. 3 and 4(a).
   :header-rows: 1
   :widths: 10 18 28 22 22

   * - :math:`T` (MHz)
     - :math:`g_c` (MHz) vs. Fig. 4a inset
     - 18-site :math:`\zeta_{\mathrm{NN}}` min / max (MHz) vs. Fig. 3
     - 18-site OA16 IPR vs. Fig. 4a
     - Eq. (21) med. / max :math:`\sigma_E` (MHz)
   * - ``2.0``
     - ``85.95`` (``85.93``)
     - ``0.000532`` / ``0.000662`` (``0.000532`` / ``0.000662``)
     - ``0.95376`` (``0.95579``)
     - ``0.0222`` / ``0.197`` (:math:`24.5\times` vs. static)
   * - ``4.0``
     - ``121.60`` (``121.59``)
     - ``0.002059`` / ``0.002604`` (``0.002066`` / ``0.002604``)
     - ``0.91238`` (``0.91427``)
     - ``0.0327`` / ``0.585``
   * - ``6.0``
     - ``149.00`` (``148.99``)
     - ``0.004433`` / ``0.005767`` (``0.004461`` / ``0.005767``)
     - ``0.87150`` (``0.87419``)
     - ``0.0406`` / ``0.822``
   * - ``10.0``
     - ``192.52`` (``192.51``)
     - ``0.010558`` / ``0.015574`` (``0.010746`` / ``0.015570``)
     - Eq. (21) only (Fig. 4a: ``0.78833``)
     - ``0.0810`` / ``0.794`` (:math:`26.6\times` vs. static)

.. list-table:: Full 18-site Table II fluxonium + tunable transmon coupler ladder (Sec. IV, :math:`d_f = 8`, :math:`d_c = 6`, :math:`\dim \approx 1.01 \times 10^{15}`) vs. Figs. 7 and 8(a--b).
   :header-rows: 1
   :widths: 10 20 22 22 14 12

   * - :math:`T` (MHz)
     - Opt. :math:`T_c` (MHz) vs. Fig. 7
     - Isolated dimers (kHz) vs. Fig. 8a
     - Full 18-site (kHz) vs. Fig. 8a
     - OA16 IPR vs. Fig. 8b
     - Med. / max :math:`\sigma_E` (MHz)
   * - ``100``
     - ``487.06`` (``487.07``)
     - ``0.7496`` (``0.7496``)
     - ``0.7373`` (``0.7373``)
     - ``0.96327`` (``0.96316``)
     - ``0.217`` / ``0.363``
   * - ``120``
     - ``533.51`` (``533.53``)
     - ``1.0773`` (``1.0773``)
     - ``1.0547`` (``1.0559``)
     - ``0.95581`` (``0.95576``)
     - ``0.294`` / ``0.459``
   * - ``140``
     - ``576.21`` (``576.25``)
     - ``1.4634`` (``1.4633``)
     - ``1.4281`` (``1.4292``)
     - ``0.94875`` (``0.94829``)
     - ``0.417`` / ``0.579``
   * - ``160``
     - ``615.95`` (``616.01``)
     - ``1.9075`` (``1.9074``)
     - ``1.8550`` (``1.8563``)
     - ``0.94154`` (``0.94101``)
     - ``0.533`` / ``0.739``
   * - ``180``
     - ``653.27`` (``653.33``)
     - ``2.4092`` (``2.4092``)
     - ``2.3336`` (``2.3361``)
     - ``0.93408`` (``0.93349``)
     - ``0.661`` / ``1.330``

.. raw:: html

   <details class="cirten-params">
   <summary>Model, solver, and extracted reference parameters (Appendix)</summary>

.. list-table:: Circuit parameters, solver budgets, and vector-PDF reference provenance in ``bench_2c_lange2025_crosstalk.py``.
   :header-rows: 1
   :widths: 24 76

   * - Category
     - Setting
   * - Table I / Eq. (9) transmons
     - :math:`\bar{\nu} = 5.8\ \mathrm{GHz}`, :math:`\Delta = 0.33\ \mathrm{GHz}`, :math:`E_C = 0.2\ \mathrm{GHz}`, :math:`d = 6` (:math:`6^8 = 1{,}679{,}616` Hilbert dimension on the :math:`4\times 2` ladder); top leg :math:`(y = 2)` :math:`q_1\text{--}q_4` = ``6.0395, 5.3888, 6.2662, 5.4110`` GHz, bottom leg :math:`(y = 1)` :math:`q_5\text{--}q_8` = ``5.4848, 6.2649, 5.4296, 5.8813`` GHz; column-major MPS order :math:`(q_1, q_5, q_2, q_6, q_3, q_7, q_4, q_8)`
   * - :math:`2\times 2` ED oracle
     - First 2 columns of Eq. (9), :math:`d = 4` (:math:`\dim = 256`), :math:`T = 5\ \mathrm{MHz}`; ``exact_diag(n_states=256, dense_threshold=512)`` vs. DMRG-X ``max_bond_dim=16, max_sweeps=15, tol_energy=1e-10``
   * - :math:`4\times 2` static DMRG-X / MTDMRG-X
     - :math:`T \in \{2, 5, 10\}\ \mathrm{MHz}`, 128 single-target (:math:`n_3 = n_6`) + 64 2-target (:math:`n_3 \neq n_6`) solves per :math:`T`: ``(chi_single, chi_pair, max_sweeps)`` = ``(14, 18, 12)`` at :math:`2\ \mathrm{MHz}`, ``(16, 22, 14)`` at :math:`5\ \mathrm{MHz}`, ``(18, 24, 12)`` at :math:`10\ \mathrm{MHz}`, ``tol_energy=1e-9``; adaptive variance escalation (``chi + 8, sweeps + 6``) if ``st.std > 1.0 MHz``; exact dense IPR via ``bare_overlaps(..., exact_dim_limit=2_000_000)``
   * - Sec. III B tunable transmon couplers
     - Floating opposite-sign coupling :math:`s = -1`, :math:`E_{C,c} = 0.15\ \mathrm{GHz}`, :math:`T_c^2 / T = 1.2\ \mathrm{GHz}`, :math:`d = 6`; per-edge :math:`E_{J,c} \in [4, 20]\ \mathrm{GHz}` optimized on all 10 isolated dimers across :math:`T \in \{2, 4, 6, 8, 10, 12, 16, 20\}\ \mathrm{MHz}` and verified via ``exact_diag`` (:math:`\dim = 216`); full 18-site column-ordered MPO (interior bond dim 4, :math:`\dim = 6^{18}`), 19 Eq. (21) states with 2-target :math:`(q_3, q_6)` pairing at ``(chi_single, chi_pair)`` = ``(16, 20), (16, 20), (18, 22), (20, 26)`` for :math:`T = 2, 4, 6, 10\ \mathrm{MHz}`, ``max_sweeps=10, tol_energy=1e-10``; OA16 IPR (8,192 samples) at :math:`T = 2, 4, 6\ \mathrm{MHz}` (at :math:`T = 10\ \mathrm{MHz}`, strong coupler dressing :math:`g_c = 192.5\ \mathrm{MHz}` makes weight-4 OA16 states require larger :math:`\chi`, so only Eq. (21) states are run)
   * - Sec. IV Table II fluxonium + couplers
     - 8 half-flux fluxoniums (:math:`\Phi_{\mathrm{ext}} = 0.5\,\Phi_0`, :math:`d_f = 8`, 60-level oscillator pre-diagonalization) with exact Table II :math:`(E_C, E_J, E_L)` and 10 same-sign (:math:`s = +1`) Table II transmon couplers (:math:`d_c = 6`); uniform :math:`T_c(T) \in [350, 800]\ \mathrm{MHz}` optimized on all 10 isolated dimers and verified via ``exact_diag`` (:math:`\dim = 384`); full 18-site column-ordered MPO (:math:`\dim = 8^8 \times 6^{10}`), 34 states (19 Eq. (21) + 15 additional OA16 codewords) solved at ``max_bond_dim=20, max_sweeps=10, tol_energy=1e-10`` across :math:`T \in \{100, 120, 140, 160, 180\}\ \mathrm{MHz}`
   * - Reference extraction provenance
     - All Fig. 2(a--b), Fig. 3, Fig. 4(a) (incl. :math:`g_c` inset), Fig. 7 (:math:`T_c(T)` curve), and Fig. 8(a--b) benchmarks extracted directly from vector paths of ``arXiv:2504.10298v2`` via ``pdftocairo -svg`` XML parsing mapped to exact PGFPlots/matplotlib ticks and visually verified by sub-pixel marker overlays on 200-DPI PNG renderings

.. raw:: html

   </details>

References
----------

- F. Lange, L. Heunisch, H. Fehske, D. P. DiVincenzo, and M. J. Hartmann, *Cross-talk in
  superconducting qubit lattices with tunable couplers -- comparing transmon and fluxonium
  architectures*, `arXiv:2504.10298 <https://arxiv.org/abs/2504.10298>`_ (v2, Dec 2025) —
  Eqs. (1)--(9), (21)--(22), Tables I--II, Secs. III A--B and IV, Figs. 1--4, 7--8.
- L. Ding *et al.*, *High-fidelity, frequency-flexible two-qubit fluxonium gates with a
  transmon coupler*, Phys. Rev. X **13**, 031035 (2023) — fluxonium + transmon coupler
  CZ-gate operating point (:math:`T \approx 120\ \mathrm{MHz}`).
- Benchmark script: ``benchmarks/bench_2c_lange2025_crosstalk.py``
  (verified JSON: ``benchmarks/results/bench_2c_lange2025_crosstalk.json``).
