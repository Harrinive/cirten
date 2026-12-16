Multi-Fluxonium Normal-Mode Cosines (Hensel et al. 2026)
========================================================

Motivation
----------

Inductively coupled multi-fluxonium processors host hybridized normal modes linked by
strongly nonlinear Josephson potentials. At half-flux bias, fluxonium eigenstates
delocalize across multiple wells so Taylor-expanding :math:`\cos(\hat{\varphi})` fails,
while exact diagonalization (ED) stalls beyond a few modes. This benchmark reproduces the
two- and three-fluxonium circuits of Hensel *et al.* (Qilimanjaro, 2026), verifying
Table V normal-mode frequencies, the Sec. III A / Sec. IV / Fig. 2(a) two-fluxonium
coupler-flux spectrum at :math:`m = 14` (:math:`\dim = 7.53\times 10^6`), and all seven
published Table VII transitions of the 11-mode three-fluxonium circuit at Hilbert
dimension :math:`1.02\times 10^9`.

System and Hamiltonian
----------------------

We build both Table IV circuits verbatim (full node capacitances, branch inductances, and
Josephson junction (JJ) energies in the Appendix below): a 7-node two-fluxonium circuit
with one tunable coupler (6 normal modes, 3 JJs) and a 12-node three-fluxonium circuit
with two tunable couplers (11 normal modes, 5 JJs). To construct the normal-mode basis,
the linearized Josephson inverse inductances :math:`E_{J,k} / (\varphi_0^2 / h)` are
added to the geometric inverse-inductance Laplacian :math:`L^{-1}` to form
:math:`L_{\mathrm{tot}}^{-1}`, where
:math:`\varphi_0 = \Phi_0 / (2\pi) = \hbar / (2e)` is the reduced flux quantum (distinct
from the magnetic flux quantum :math:`\Phi_0 = h / (2e)`). Solving the generalized
eigenproblem
:math:`8\tfrac{e^2}{2h}\tfrac{\varphi_0^2}{h} L_{\mathrm{tot}}^{-1} \mathbf{v}_\mu = \omega_\mu^2 C \mathbf{v}_\mu`
and dropping the global-phase zero mode yields :math:`C`-orthogonal normal modes (matrix
:math:`M` normalized to :math:`\max_i |M_{i\mu}| = 1`, ordered in ascending
:math:`\omega_\mu`), modal charging energies :math:`E_{C,\mu}`, and geometric inductive
couplings :math:`E_{L,\mu\nu} = (\varphi_0^2 / h)(M^\top L^{-1} M)_{\mu\nu}`. Because
:math:`L_{\mathrm{tot}}^{-1}` includes the linearized JJs whereas :math:`L^{-1}` retains
only the geometric inductors, :math:`E_{L,\mu\nu}` is off-diagonal in the normal-mode
basis and the bare harmonic frequencies
:math:`\Omega_\mu = 2\sqrt{2 E_{C,\mu} E_{L,\mu\mu}}` differ from the linearized
frequencies :math:`\omega_\mu`.

Quantizing each mode in :math:`m_\mu` Fock levels with
:math:`\hat{\phi}_\mu = \phi_{\mathrm{zpf},\mu}(\hat{a}_\mu + \hat{a}_\mu^\dagger)`,

.. math::

   H = \sum_{\mu=0}^{N_m-1} \Omega_\mu \!\left(\hat{a}_\mu^\dagger \hat{a}_\mu + \tfrac{1}{2}\right)
       + \sum_{\mu < \nu} E_{L,\mu\nu}\,\hat{\phi}_\mu \hat{\phi}_\nu
       - \sum_{k \in \mathrm{JJs}} E_{J,k} \cos\!\left(\sum_{\mu=0}^{N_m-1} \alpha_{k\mu} \hat{\phi}_\mu + \theta_k\right),

where :math:`\alpha_{k\mu} = M_{i_k,\mu} - M_{j_k,\mu}` and
:math:`\theta_k = 2\pi \Phi_k / \Phi_0`. Since distinct normal-mode phase operators
commute, every non-local multi-mode cosine factorizes exactly—with no Taylor
truncation—into two rank-1 operator strings:

.. math::

   -E_{J,k}\cos\!\left(\sum_{\mu=0}^{N_m-1} \alpha_{k\mu}\hat{\phi}_\mu + \theta_k\right)
   = -\frac{E_{J,k}}{2} e^{i\theta_k} \prod_{\mu=0}^{N_m-1} \exp\!\left(i\alpha_{k\mu}\hat{\phi}_\mu\right)
     + \mathrm{h.c.}

On the 6-mode two-fluxonium circuit, both qubits sit at half flux
(:math:`\Phi_{q_1} = \Phi_{q_2} = 0.5\,\Phi_0`) across the Sec. IV six-point coupler-flux
grid :math:`\Phi_c/\Phi_0 \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}` at the uniform working
cutoff :math:`m = 14` (:math:`\dim = 7.53\times 10^6`). Coupler flux tilts both qubits
identically, opening the lowest gap to a published maximum of :math:`1.076\ \mathrm{GHz}`
at :math:`\Phi_c = 0.3\,\Phi_0`, while :math:`\Phi_c = 0` and :math:`0.5\,\Phi_0` host
sub-MHz near-degenerate doublets. On the 11-mode three-fluxonium circuit, we target the
exact Table VII working point—all three qubits at half flux
(:math:`\Phi_{q_{1,2,3}} = 0.5\,\Phi_0`) and both couplers unbiased
(:math:`\Phi_{c_{1,2}} = 0`)—at the Table VI working cutoff of 12 Fock levels on the 5
low modes and 4 on the 2 intermediate and 4 stiff modes
(:math:`12^5 \times 4^6 = 1.02\times 10^9` states).

.. figure:: _figures/qilimanjaro2026_cosines_schematic.svg
   :width: 86%
   :align: center

   Normal-mode MPO structure for the 6-mode (two-fluxonium) and 11-mode (three-fluxonium)
   circuits: a dense bilinear geometric-inductance layer :math:`E_{L,\mu\nu}` combined
   with full-chain multi-site Josephson cosine strings
   :math:`-E_{J,k}\cos(\sum_\mu \alpha_{k\mu}\hat{\phi}_\mu + \theta_k)`. Even with 5
   full-chain cosines on 11 modes (:math:`\dim = 1.02\times 10^9`), MPO compression keeps
   bond dimension :math:`D = 17`.

Method
------

- **Built-in cirten capabilities:** Each normal mode is a :class:`~cirten.Site`.
  :class:`~cirten.MPOBuilder` assembles local harmonic terms
  (:meth:`~cirten.MPOBuilder.add_local`), off-diagonal geometric inductances
  (:meth:`~cirten.MPOBuilder.add_bilinear`), and exact multi-mode cosine strings via
  :meth:`~cirten.MPOBuilder.add_string` with ``add_hc=True``. Calling
  :meth:`~cirten.MPOBuilder.build` compresses the :class:`~cirten.MPO` to :math:`D = 10`
  (6 modes) and :math:`D = 17` (11 modes). Spectra and exact uncertainties
  :math:`\sigma_E = \sqrt{\operatorname{Var}_H(\psi)}` come from density matrix
  renormalization group (:func:`~cirten.dmrg`, bond dimension ``max_bond_dim`` denoted
  :math:`\chi` in plots and tables; :class:`~cirten.SpectrumResult`), cross-checked on the
  identical MPO via :func:`~cirten.exact_diag`. Following Hensel *et al.* Table VI, we
  solve 2 extra states beyond the quoted manifold at near-degenerate or multi-mode
  working points (``n_states = 8`` keeping 6 at :math:`\Phi_c = 0.5\,\Phi_0`, and
  ``n_states = 10`` keeping 8 on the 11-mode circuit) so out-of-order states cannot skip
  a low-lying doublet partner.
- **Benchmark-side setup:** Verbatim Table IV capacitance and inverse-inductance
  Laplacians, generalized eigensolve (``scipy.linalg.eigh``) for :math:`M`,
  :math:`\omega_\mu`, and :math:`\Omega_\mu`, local Fock exponentials
  :math:`\exp(i\alpha_{k\mu}\hat{\phi}_\mu)` via ``scipy.linalg.expm``, and a companion
  Appendix A unrounded-design-rule check (solving :math:`E_{J,q}` from the published
  isolated half-flux frequency :math:`f_{01} = 750\ \mathrm{MHz}` via
  ``scipy.optimize.brentq``). Flux points and bond-dimension sweeps run in parallel via
  ``ProcessPoolExecutor``.

Results and Verification
------------------------

.. figure:: _figures/qilimanjaro2026_cosines_results.svg
   :width: 95%
   :align: center

   **(a)** Two-fluxonium 6-mode spectrum at the working Fock cutoff :math:`m = 14`
   (:math:`\dim = 7.53\times 10^6`, :math:`\Phi_{q_{1,2}} = 0.5\,\Phi_0`) across the
   Sec. IV coupler-flux grid :math:`\Phi_c/\Phi_0 \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}`:
   ``cirten`` DMRG (filled circles and solid curves) matches the vector-extracted
   Hensel *et al.* Fig. 2(a) exact-reference rings (open circles) to
   :math:`\le 0.11\ \mathrm{MHz}` across all 30 transitions and
   reproduces the published Sec. III A peak gap :math:`E_1 - E_0 = 1.076\ \mathrm{GHz}`
   at :math:`\Phi_c = 0.3\,\Phi_0` to :math:`0.08\ \mathrm{MHz}`.
   **(b)** Three-fluxonium 11-mode spectrum at the exact Table VII working point
   (:math:`\dim = 1.02\times 10^9`, :math:`D = 17`, :math:`\Phi_{q_{1,2,3}} = 0.5\,\Phi_0`,
   :math:`\Phi_{c_{1,2}} = 0`): all 7 transitions from ``cirten`` DMRG at
   ``max_bond_dim = 64`` (filled circles) compared against Hensel *et al.* Table VII
   (cap-128 ITensor, open squares), alongside bond-dimension convergence from
   :math:`\chi = 32` to :math:`64`.

All checks pass (``passed: true``, wall time ``1643.75 s``). All 6+6 two-fluxonium
normal modes match Table V within its :math:`10^{-3}\ \mathrm{GHz}` (:math:`1\ \mathrm{MHz}`)
published rounding (:math:`\le 0.48\ \mathrm{MHz}`), while verbatim 3-significant-figure
Table IV parameters on the 11-mode circuit match Table V within :math:`3.35\ \mathrm{MHz}`
(:math:`0.016\%` at :math:`21.56\ \mathrm{GHz}`). Restoring the exact unrounded
Appendix A design relations (:math:`E_{L,c} = 10.0\ \mathrm{GHz}`,
:math:`E_{L,q} = 2.00\ \mathrm{GHz}`, :math:`L_{\mathrm{end}} = 3 L_4 + 2 L_c`,
:math:`L_{\mathrm{br}} = 2 L_4 + L_c`, and isolated half-flux :math:`f_{01} = 750\ \mathrm{MHz}`,
yielding :math:`E_{J,q} = 3.6965\ \mathrm{GHz}` which rounds to Table IV's
:math:`3.70\ \mathrm{GHz}`) reduces all 22 normal-mode residuals to
:math:`\le 0.53\ \mathrm{MHz}`.

At the small cutoff :math:`m = 5`, :func:`~cirten.dmrg` reproduces all 6
:func:`~cirten.exact_diag` eigenstates across :math:`\Phi_c/\Phi_0 \in \{0, 0.25, 0.5\}`
to :math:`\le 2.8\times 10^{-7}\ \mathrm{MHz}`. At the working cutoff :math:`m = 14`
(:math:`\dim = 7.53\times 10^6`), ``cirten`` reproduces all 30 transitions across the
Sec. IV six-point grid to :math:`\le 0.11\ \mathrm{MHz}` against the
vector-extracted Fig. 2(a) exact-reference rings (approaching the :math:`\sim 0.04\ \mathrm{MHz}`
PDF coordinate quantization floor)—including the sub-MHz near-degenerate splittings at
:math:`\Phi_c = 0` (:math:`0.98\ \mathrm{MHz}` vs.
:math:`0.95\ \mathrm{MHz}`) and :math:`\Phi_c = 0.5\,\Phi_0`
(:math:`0.53\ \mathrm{MHz}` vs. :math:`0.50\ \mathrm{MHz}`)—and matches
the Sec. III A peak gap :math:`1.076\ \mathrm{GHz}` at :math:`\Phi_c = 0.3\,\Phi_0` to
:math:`0.08\ \mathrm{MHz}` (:math:`0.008\%`).
Increasing ``max_bond_dim`` from ``24`` to ``48`` at :math:`\Phi_c = 0.3\,\Phi_0`
(and from ``24`` to ``32`` at the near-degenerate :math:`\Phi_c = 0` endpoint) shifts
transitions by :math:`\le 5.0\times 10^{-5}\ \mathrm{MHz}` while reducing :math:`\max\sigma_E`
to :math:`0.041\ \mathrm{MHz}` at :math:`\Phi_c = 0.3\,\Phi_0`.

On the 11-mode three-fluxonium circuit at the exact Table VII working point
(:math:`\dim = 1.02\times 10^9`, :math:`D = 17`), ``cirten`` resolves all 8 lowest
eigenstates (7 transitions) with ``max_bond_dim = 32`` and ``64`` agreeing to
:math:`\le 0.236\ \mathrm{MHz}` (consistent with Table II's
:math:`0.260\ \mathrm{MHz}` cap-32 convergence against cap 128) while cutting
:math:`\max\sigma_E` from :math:`103.5` to
:math:`21.4\ \mathrm{MHz}`. With verbatim 3-significant-figure Table IV
inputs, all 7 transitions agree with published Table VII to
:math:`1.47\text{--}5.08\ \mathrm{MHz}`
(:math:`0.29\text{--}0.36\%`), showing a uniform
:math:`\approx -0.3\%` shift. The companion Appendix A unrounded-design-rule check at ``max_bond_dim = 32`` confirms
that this uniform offset stems directly from Table IV's three-significant-figure printing
rounding (Table IV notes that its printed values are rounded from unrounded design
inputs), collapsing the lowest three transition residuals to
:math:`\le 0.28\ \mathrm{MHz}` (within Table VII's :math:`1\ \mathrm{MHz}`
printed rounding).

.. list-table:: Verified metrics from ``benchmarks/results/bench_2e_qilimanjaro2026_cosines.json``.
   :header-rows: 1
   :widths: 26 22 26 26

   * - Verification test
     - Hilbert space / :math:`D`
     - Metric checked
     - Measured result
   * - Table V modes (6-mode)
     - 7-node Table IV
     - :math:`\max |\Delta \omega_\mu|`, :math:`\max |\Delta \Omega_\mu|`
     - :math:`0.40\ \mathrm{MHz}`, :math:`0.48\ \mathrm{MHz}`
   * - Table V modes (11-mode)
     - 12-node Table IV
     - Verbatim / unrounded design rules
     - :math:`3.35\ \mathrm{MHz}` (:math:`0.016\%`) / :math:`0.53\ \mathrm{MHz}`
   * - 6-mode :math:`m = 5` ED parity check
     - :math:`\dim = 15{,}625`, :math:`D = 10`
     - Max 5-trans. err (:math:`\Phi_c/\Phi_0 \in \{0, 0.25, 0.5\}`)
     - :math:`\le 2.8\times 10^{-7}\ \mathrm{MHz}` (:math:`E_0 \le 1.5\times 10^{-7}\ \mathrm{MHz}`)
   * - 6-mode :math:`m = 14` Sec. IV sweep
     - :math:`\dim = 7.53\times 10^6`, :math:`D = 10`
     - Peak gap vs. :math:`1.076\ \mathrm{GHz}` / max err vs. Fig. 2(a)
     - :math:`1.07608\ \mathrm{GHz}` (:math:`0.08\ \mathrm{MHz}`) / :math:`\le 0.11\ \mathrm{MHz}` (30 pts)
   * - 6-mode :math:`m = 14` bond conv.
     - :math:`\dim = 7.53\times 10^6`
     - :math:`\chi = 24 \to 48` (:math:`\Phi_c = 0.3\,\Phi_0`) & :math:`\chi = 24 \to 32` (:math:`\Phi_c = 0`) / :math:`\max\sigma_E`
     - :math:`\le 5.0\times 10^{-5}\ \mathrm{MHz}` / :math:`0.041\ \mathrm{MHz}`
   * - 11-mode Table VII (verbatim Table IV)
     - :math:`\dim = 1.02\times 10^9`, :math:`D = 17`
     - 7 trans. vs. Table VII (:math:`\chi = 64`) / :math:`\chi = 32 \to 64` diff
     - :math:`\le 5.08\ \mathrm{MHz}` (:math:`\le 0.36\%`) / :math:`\le 0.236\ \mathrm{MHz}` (:math:`\max\sigma_E = 21.4\ \mathrm{MHz}`)
   * - 11-mode Table VII (Appendix A rules)
     - :math:`\dim = 1.02\times 10^9`, :math:`D = 17`
     - Lowest 3 trans. vs. Table VII (:math:`\chi = 32`)
     - :math:`\le 0.28\ \mathrm{MHz}` (within :math:`1\ \mathrm{MHz}` table rounding)

.. list-table:: Three-fluxonium 11-mode transitions at the exact Table VII working point (:math:`\Phi_{q_{1,2,3}} = 0.5\,\Phi_0`, :math:`\Phi_{c_{1,2}} = 0`, :math:`\dim = 1.02\times 10^9`).
   :header-rows: 1
   :widths: 10 18 18 18 18 18

   * - Level :math:`k`
     - Table VII (GHz)
     - ``cirten`` :math:`\chi = 32` (GHz)
     - ``cirten`` :math:`\chi = 64` (GHz)
     - :math:`\chi = 64` diff (MHz / %)
     - :math:`\chi = 32 \to 64` (MHz)
   * - 1
     - ``0.422``
     - ``0.42053``
     - ``0.42053``
     - ``-1.47 MHz (0.35%)``
     - ``0.007 MHz``
   * - 2
     - ``0.705``
     - ``0.70293``
     - ``0.70285``
     - ``-2.15 MHz (0.30%)``
     - ``0.083 MHz``
   * - 3
     - ``0.816``
     - ``0.81349``
     - ``0.81357``
     - ``-2.43 MHz (0.30%)``
     - ``0.076 MHz``
   * - 4
     - ``1.038``
     - ``1.03448``
     - ``1.03433``
     - ``-3.67 MHz (0.35%)``
     - ``0.148 MHz``
   * - 5
     - ``1.220``
     - ``1.21629``
     - ``1.21621``
     - ``-3.79 MHz (0.31%)``
     - ``0.087 MHz``
   * - 6
     - ``1.477``
     - ``1.47224``
     - ``1.47214``
     - ``-4.86 MHz (0.33%)``
     - ``0.101 MHz``
   * - 7
     - ``1.771``
     - ``1.76616``
     - ``1.76592``
     - ``-5.08 MHz (0.29%)``
     - ``0.235 MHz``

.. raw:: html

   <details class="cirten-params">
   <summary>Model and solver parameters (Appendix)</summary>

.. list-table:: Table IV circuit parameters and solver settings used in ``bench_2e_qilimanjaro2026_cosines.py``.
   :header-rows: 1
   :widths: 24 76

   * - Category
     - Setting
   * - Physical constants
     - :math:`e^2 / (2h) = 19.370155\ \mathrm{GHz}\cdot\mathrm{fF}`, :math:`\varphi_0^2 / h = 163.46151\ \mathrm{GHz}\cdot\mathrm{nH}`
   * - 6-mode circuit (7 nodes, Table IV)
     - Node ground capacitances :math:`50.0\ \mathrm{fF}` on nodes 1--7; branch capacitances :math:`10.0\ \mathrm{fF}` on :math:`(1,2),(5,6)`; branch inductances :math:`50.0\ \mathrm{nH}` on :math:`(1,4),(4,5),(2,3),(6,7)` and :math:`7.8\ \mathrm{nH}` on :math:`(3,4),(4,7)`; JJs :math:`E_{J,q_{1,2}} = 8.98\ \mathrm{GHz}` on :math:`(1,2),(5,6)` and :math:`E_{J,c} = 3.5\ \mathrm{GHz}` on :math:`(3,7)`
   * - 11-mode circuit (12 nodes, Table IV)
     - Node ground capacitances :math:`70.0\ \mathrm{fF}` on nodes :math:`1,2,6,7,11,12` and :math:`25.0\ \mathrm{fF}` on nodes :math:`3,4,5,8,9,10`; branch capacitances :math:`10.0\ \mathrm{fF}` on :math:`(1,2),(6,7),(11,12)`; branch inductances :math:`14.3\ \mathrm{nH}` on :math:`(2,3),(5,6),(7,8),(10,11)`, :math:`8.17\ \mathrm{nH}` on :math:`(3,5),(4,5),(8,10),(9,10)`, :math:`59.3\ \mathrm{nH}` on :math:`(1,5),(12,9)`, and :math:`36.8\ \mathrm{nH}` on :math:`(4,10)`; JJs :math:`E_{J,q_{1,2,3}} = 3.70\ \mathrm{GHz}` on :math:`(1,2),(6,7),(11,12)` and :math:`E_{J,c_{1,2}} = 10.0\ \mathrm{GHz}` on :math:`(4,3),(8,9)`
   * - 11-mode Appendix A design rules
     - Exact unrounded design check: :math:`E_{L,c} = 10.0\ \mathrm{GHz}` (:math:`L_c = 8.1731\ \mathrm{nH}`), :math:`E_{L,q} = 2.00\ \mathrm{GHz}` (:math:`L_4 = 14.3029\ \mathrm{nH}`, :math:`L_{\mathrm{end}} = 3 L_4 + 2 L_c = 59.2548\ \mathrm{nH}`, :math:`L_{\mathrm{br}} = 2 L_4 + L_c = 36.7788\ \mathrm{nH}`), and isolated half-flux :math:`f_{01} = 750\ \mathrm{MHz}` (:math:`E_{J,q} = 3.6965\ \mathrm{GHz}`)
   * - MPO compression
     - ``MPOBuilder.build(rtol=1e-13, abs_tol=1e-13, compress=True)``; non-trivial cosine factors included for :math:`|\alpha_{k\mu}| > 10^{-12}`
   * - 6-mode solvers
     - ED parity check (:math:`m = 5` uniform, :math:`\Phi_{q_{1,2}} = 0.5\,\Phi_0`, :math:`\Phi_c/\Phi_0 \in \{0, 0.25, 0.5\}`): ``exact_diag(n_states=6, dense_threshold=256)`` vs. ``dmrg(n_states=6, max_bond_dim=48, max_sweeps=30, tol_energy=1e-9)``; Sec. IV working sweep (:math:`m = 14` uniform, :math:`\Phi_c/\Phi_0 \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5\}`): ``dmrg(max_bond_dim=24, max_sweeps=25, tol_energy=1e-8, tol_entropy=1e-5)`` (``n_states=8`` keeping 6 at :math:`\Phi_c = 0.5\,\Phi_0`), plus ``max_bond_dim=12`` at :math:`\Phi_c = 0.3\,\Phi_0` and warm-started two-site refinement (``mixer=False``) to ``max_bond_dim=48`` at :math:`\Phi_c = 0.3\,\Phi_0` and ``max_bond_dim=32`` at :math:`\Phi_c = 0`
   * - 11-mode solver
     - Table VI working cutoffs ``[12, 12, 12, 12, 12, 4, 4, 4, 4, 4, 4]`` (ascending :math:`\omega_\mu`), Table VII working flux :math:`\Phi_{q_{1,2,3}} = 0.5\,\Phi_0`, :math:`\Phi_{c_{1,2}} = 0`; ``dmrg(n_states=10, max_bond_dim=32, max_sweeps=20, tol_energy=1e-6, tol_entropy=1e-4)`` keeping the lowest 8 states, followed by warm-started two-site refinement of those 8 eigenstates at ``max_bond_dim=64`` (``init_state``, ``orthogonal_to``, ``two_site=True``, ``mixer=False``, full-precision transitions stored in JSON); companion Appendix A unrounded check uses ``n_states=5`` keeping lowest 4 states at ``max_bond_dim=32`` (``max_sweeps=25, tol_energy=1e-7, tol_entropy=1e-5``)

.. raw:: html

   </details>

References
----------

- C. Hensel, A. N. Cáliz, P. Torrente, M. Hita-Pérez, and A. Riera (Qilimanjaro Quantum Tech),
  *Tensor-network simulation of strongly coupled multi-fluxonium circuits*, arXiv:2611.05627
  (2026), Secs. II B, III A, and IV--V, Tables II and IV--VII, Appendix A, and Fig. 2(a).
- Benchmark script: ``benchmarks/bench_2e_qilimanjaro2026_cosines.py``
  (verified JSON: ``benchmarks/results/bench_2e_qilimanjaro2026_cosines.json``).
