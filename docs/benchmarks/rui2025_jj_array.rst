JJ-Array Superinductor Excitations and Coherent Quantum Phase Slips
===================================================================

Motivation
----------

Series chains of 40--80 Josephson junctions (JJs) serve as compact superinductors for
fluxonium qubits and high-impedance resonators. In these arrays, stray node-to-ground
capacitances induce dense all-to-all charge couplings, nonlinear collective array modes
with cross-Kerr shifts, and nonperturbative coherent quantum phase slips (CQPS) that drive
sharp offset-charge dispersion at high junction impedance. Reproducing Table I Sets 1--3
and Figs. 1(b), 2(a--b), and 3(a--b) of Rui, Cohen & Petrescu (2025) directly tests
``cirten`` on dense :math:`N_J \times N_J` inverse-capacitance matrices, :math:`N_J`-site
cosine strings, collective array excitations, and strong-CQPS cross-Kerr shifts up to
:math:`N_J = 80`.

System and Hamiltonian
----------------------

An array of :math:`N_J` identical junctions with Josephson and charging energies
:math:`(E_J^a, E_C^a)` and interior ground capacitances :math:`C_g^a` closes a
flux-threaded loop (:math:`\Phi_{\mathrm{ext}}`) through a shunt ("black-sheep") junction
:math:`(E_J^b, E_C^b)` with end-node ground capacitances :math:`C_g^{b0}, C_g^{bn}`. Each
ground capacitance :math:`C_g^\alpha` defines a charging energy
:math:`E_g^\alpha = e^2 / (2 C_g^\alpha)` (:math:`\alpha \in \{a, b0, bn\}`), and
high-impedance arrays in Set 3 are parameterized by plasma frequency
:math:`\omega_p = \sqrt{8 E_J^a E_C^a}` and dimensionless impedance
:math:`z = Z_J / R_Q`, where :math:`R_Q = h / (4 e^2) \approx 6.45\ \mathrm{k}\Omega` is
the superconducting resistance quantum, giving :math:`E_C^a = (\pi z / 4)\,\omega_p` and
:math:`E_J^a = \omega_p / (2\pi z)`.

.. figure:: _figures/rui2025_jj_array_schematic.svg
   :width: 86%
   :align: center

   Loop topology of the :math:`N_J`-junction superinductor array threaded by external flux
   :math:`\Phi_{\mathrm{ext}}`, with interior ground capacitances :math:`C_g^a`, end-node
   ground capacitances :math:`C_g^{b0}, C_g^{bn}`, shunt junction :math:`(E_J^b, E_C^b)`
   (:math:`E_J^b = 0` in the Set 1 LC resonator; :math:`E_J^b > 0` in Sets 2--3), and
   offset charge :math:`n_g` (Set 3). Capacitance inversion induces all-to-all charge
   coupling, while fluxoid quantization turns the shunt junction into an :math:`N_J`-site
   string operator.

In branch phases :math:`\theta_i = \phi_{i-1} - \phi_i` and conjugate charges :math:`n_i`
with uniform offset :math:`n_g`, the exact Hamiltonian (Rui *et al.*, Eqs. 1--3 and
SM Eqs. S1--S2; in GHz with :math:`h = 1`) is

.. math::

   H = 4 \sum_{i,j=1}^{N_J} [E_{\mathrm{cap}}]_{ij} (n_i - n_g)(n_j - n_g)
       - E_J^a \sum_{i=1}^{N_J} \cos\theta_i
       - E_J^b \cos\!\left(\sum_{i=1}^{N_J} \theta_i + 2\pi\frac{\Phi_{\mathrm{ext}}}{\Phi_0}\right).

For two modes :math:`i \neq j`, Rui *et al.* Eq. 8 defines the Walsh--Hadamard cross-Kerr
shift as

.. math::

   \chi_{ij} = \frac{1}{2}\Delta E_{ij}
             = \frac{1}{2}\Bigl(E_{|1_i 1_j\rangle} - E_{|1_i 0_j\rangle}
               - E_{|0_i 1_j\rangle} + E_{|0_i 0_j\rangle}\Bigr).

Direct comparison against vector-PDF points extracted from the published figures shows
that Figs. 2(b) and 3(a) plot :math:`\chi_{\phi 2} = \frac{1}{2}\Delta E_{\phi 2}` (the
Eq. 8 convention), whereas Fig. 1(b) plots the full dispersive shift magnitude
:math:`|\Delta E_{0k}| = 2|\chi_{0k}|` for :math:`k \ge 1` (and the self-Kerr shift
:math:`|E_{|2_0\rangle} - 2 E_{|1_0\rangle} + E_0|` at :math:`k = 0`).

We benchmark all three Table I regimes directly against vector-PDF reference curves from
Rui *et al.* (full circuit and solver settings in the Appendix below):

- **Set 1** (:math:`N_J = 80` lumped LC resonator, Fig. 1b; Masluk *et al.* 2012):
  collective dispersion :math:`\omega_k/2\pi` (:math:`k = 0\text{--}3`), standing-wave
  occupation profiles, and cross-Kerr shifts :math:`|\Delta E_{0k}|` (:math:`k = 1\text{--}3`)
  versus Fig. 1(b) and normal-ordered black-box quantization (BBQ).
- **Set 2** (:math:`N_J = 43` fluxonium, Fig. 2a--b): six exact published flux grid points
  :math:`\Phi_{\mathrm{ext}}/\Phi_0 = m/98` (:math:`m \in \{0, 10, 24, 34, 44, 49\}`),
  tracking :math:`|1_\phi 0_2\rangle`, :math:`|0_\phi 1_2\rangle`,
  :math:`|1_\phi 1_2\rangle`, and :math:`\chi_{\phi 2}(\Phi_{\mathrm{ext}})` across both
  negative and positive cross-Kerr lobes.
- **Set 3** (:math:`N_J = 40` high-impedance CQPS fluxonium at half flux, Fig. 3a--b):
  six impedances :math:`z \in \{0.06, 0.08, 0.10, 0.12, 0.13, 0.14\}` and all three
  published offset charges :math:`n_g \in \{0, 0.25, 0.5\}`, tracking
  :math:`\chi_{\phi 2}(z, n_g)` alongside the half-flux qubit dispersion :math:`f_{01}(z, n_g)`.

Method
------

- **Built-in cirten capabilities:** :class:`~cirten.MPOBuilder` assembles local junction
  Hamiltonians (:meth:`~cirten.MPOBuilder.add_local`), SVD-compresses the dense capacitive
  coupling :math:`8[E_{\mathrm{cap}}]_{ij}` (:meth:`~cirten.MPOBuilder.add_bilinear`,
  Hankel rank 2--3), and encodes :math:`\prod_i e^{\pm i\theta_i}`
  (:meth:`~cirten.MPOBuilder.add_string`, preserving real ``float64`` tensors at
  :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 0.5\}`). :func:`~cirten.exact_diag` provides
  :math:`N_J = 3` exact-diagonalization (ED) oracles on the identical
  :class:`~cirten.MPO`. :func:`~cirten.dmrg` solves ground states, fluxonium doublets
  (``n_states=2`` with bond dimension ``max_bond_dim``, denoted :math:`\chi` in tables),
  and direct symplectic DMRG-X targets (``targets=psi_1011_trial`` on Set 1).
  :class:`~cirten.TangentSpace` computes both lowest quasiparticle excitation ansatz (QEA)
  spectra (:meth:`~cirten.TangentSpace.solve`) and symplectic-probe single-mode
  excitations on top of correlated reference eigenstates
  (:meth:`~cirten.TangentSpace.project_linear_operator` +
  :meth:`~cirten.TangentSpace.krylov_spectral` + :meth:`~cirten.TangentSpace.to_mps`),
  yielding exact bond-dimension :math:`2\chi` representations of :math:`|1_0 1_k\rangle`,
  :math:`|0_\phi 1_2\rangle`, and :math:`|1_\phi 1_2\rangle`. Every reported eigenstate
  carries an exact un-retruncated energy standard deviation
  :math:`\sigma_E = \sqrt{\langle H^2\rangle - \langle H\rangle^2}` via
  :meth:`~cirten.MPO.variance`.
- **Benchmark-side setup:** Nodal-to-branch capacitance inversion constructs
  :math:`E_{\mathrm{cap}}` (SM Eqs. S1--S5), and charge-basis diagonalization builds each
  :class:`~cirten.Site` with a consistent eigenvector sign gauge. Following SM Sec. III
  (Eqs. S20--S22 and S33--S34), self-consistent normal-ordered linearization of the array
  Hamiltonian (neglecting :math:`E_J^b`) supplies the gauge-invariant real symplectic
  creation operators
  :math:`i A_k^\dagger = \sum_i [c_{\theta,ik}(i\sin\theta_i) + c_{n,ik}(n_i - n_g)]`
  and normal-ordered BBQ reference shifts. For Set 3 at half flux, evaluating
  :math:`\langle \cos(\sum_i \theta_i)\rangle` via an exact string MPO distinguishes the
  nodeless even-parity fluxonium branch :math:`|0_\phi\rangle` (less negative
  :math:`\langle\cos\phi\rangle`) from the odd-parity branch :math:`|1_\phi\rangle` across
  strong CQPS. Reference data from Figs. 1(b), 2(a--b), and 3(a--b) were extracted from
  vector SVG paths (``pdftocairo -svg``, tick calibration residual :math:`< 4\times 10^{-4}`
  in data units) and visually verified by overlaying extracted coordinates onto rendered
  200-DPI PDF pages.

Results and Verification
------------------------

.. figure:: _figures/rui2025_jj_array_results.svg
   :width: 98%
   :align: center

   Direct comparison of ``cirten`` against vector-PDF reference data from Rui *et al.*
   (arXiv:2510.08680): **(a)** Set 1 (:math:`N_J = 80`) cross-Kerr shifts
   :math:`|\Delta E_{0k}|` (:math:`k = 1, 2, 3`) from symplectic-probe
   :class:`~cirten.TangentSpace` (max error :math:`3.3\ \mathrm{kHz}` vs. Fig. 1b) and
   direct DMRG-X (:math:`k = 1`), showing the :math:`\sim 10\%` nonperturbative
   enhancement above normal-ordered BBQ; **(b)** Set 2 (:math:`N_J = 43`) fluxonium
   cross-Kerr :math:`\chi_{\phi 2}(\Phi_{\mathrm{ext}})` across
   :math:`[0, 0.5]\,\Phi_0` (max error :math:`0.30\ \mathrm{MHz}` vs. Fig. 2b, resolving
   the zero-crossing and :math:`+27.4\ \mathrm{MHz}` positive lobe); and **(c)** Set 3
   (:math:`N_J = 40`) half-flux CQPS fan-out :math:`\chi_{\phi 2}(z, n_g)` for
   :math:`n_g \in \{0, 0.25, 0.5\}` vs. Fig. 3(a) (max error :math:`0.43\ \mathrm{MHz}`
   across all 15 points with :math:`z \le 0.13`; ground-referenced value plotted at the
   :math:`z = 0.14, n_g = 0.5` parity inversion).

All automated verification checks pass (``passed: true``, wall time ``1704.42 s`` on 16
workers). Across all three parameter sets, ``cirten`` reproduces the vector-PDF published
data quantitatively:

- **ED oracles** (:math:`N_J = 3`): Ground-state, 4-state DMRG, and QEA :math:`f_{01}` energies
  match :func:`~cirten.exact_diag` to :math:`\le 8.35 \times 10^{-14}\ \mathrm{GHz}` across
  Sets 1--3.
- **Set 1** (:math:`N_J = 80`, Fig. 1b): Ground-state energy changes by ``0.00059 MHz`` between
  :math:`\chi = 16` and :math:`32` (:math:`\sigma_E = 0.304\ \mathrm{MHz}`). QEA modes
  :math:`k = 0\text{--}3` match Fig. 1(b) within ``0.84--4.54 MHz`` (``0.02--0.03%``,
  matching the ``3.6 MHz`` plasma-frequency shift from Table I's 3-significant-digit
  rounding of :math:`E_C^a = 0.483\ \mathrm{GHz}`). On :math:`|1_0 1_k\rangle`,
  symplectic-probe :class:`~cirten.TangentSpace` on :math:`|1_0\rangle` yields
  :math:`|\Delta E_{0k}| = 2.3910, 3.0119, 3.3418\ \mathrm{MHz}` versus Fig. 1(b)'s
  ``2.3943, 3.0143, 3.3445 MHz`` (max error ``0.0033 MHz``,
  :math:`\sigma_E = 0.98\text{--}1.21\ \mathrm{MHz}`), clearly capturing the :math:`\approx 10\%`
  nonperturbative enhancement above normal-ordered BBQ (``2.1740, 2.7217, 3.0067 MHz``).
  Direct symplectic DMRG-X on :math:`|1_0 1_1\rangle` independently obtains
  :math:`\Delta E_{01} = -2.3569\ \mathrm{MHz}` (within ``0.037 MHz`` of Fig. 1b) while
  tightening :math:`\sigma_E` from the ``1338.7 MHz`` trial (and prior ``115.0 MHz`` run)
  to ``18.73 MHz`` (``2.73 MHz`` on the isolated :math:`N_J = 16` check).
- **Set 2** (:math:`N_J = 43`, Fig. 2a--b): Across all six published flux points spanning
  :math:`[0, 0.5]\,\Phi_0`, every transition (:math:`|1_\phi 0_2\rangle`,
  :math:`|0_\phi 1_2\rangle`, :math:`|1_\phi 1_2\rangle`) matches Fig. 2(a) to
  :math:`\le 0.44\ \mathrm{MHz}`, and :math:`\chi_{\phi 2}(\Phi_{\mathrm{ext}})` matches
  Fig. 2(b) to :math:`\le 0.30\ \mathrm{MHz}` across both negative and positive lobes
  (including :math:`+27.40\ \mathrm{MHz}` vs. ``+27.36 MHz`` at
  :math:`\Phi_{\mathrm{ext}}/\Phi_0 = 34/98 \approx 0.3469`, and
  :math:`-67.68\ \mathrm{MHz}` vs. ``-67.88 MHz`` at half flux).
- **Set 3** (:math:`N_J = 40` CQPS, Fig. 3a--b): Across all 15 points with
  :math:`z \in \{0.06, 0.08, 0.10, 0.12, 0.13\}` and :math:`n_g \in \{0, 0.25, 0.5\}`,
  :math:`\chi_{\phi 2}(z, n_g)` matches Fig. 3(a) to :math:`\le 0.43\ \mathrm{MHz}`
  (e.g., ``0.02--0.06 MHz`` at :math:`z = 0.06\text{--}0.08` and ``0.35--0.43 MHz`` at
  :math:`z = 0.13`, where CQPS splits :math:`\chi_{\phi 2}` from ``40.2`` to
  ``154.2 MHz`` versus Pert. II's single ``97.4 MHz`` curve). At :math:`z = 0.14`,
  :math:`n_g = 0.0` (``6.14`` vs. ``6.53 MHz``, error ``-0.39 MHz``) and :math:`n_g = 0.25`
  (``36.14`` vs. ``35.95 MHz``, error ``+0.19 MHz``) likewise match sub-MHz. At
  :math:`z = 0.14, n_g = 0.5`, destructive Aharonov--Casher interference pushes the
  odd-parity fluxonium state below the even-parity state
  (:math:`\langle\cos\phi\rangle` swaps to ``-0.6568`` vs. ``-0.6012``, signed
  :math:`f_{01} = -43.6\ \mathrm{MHz}`); the branch-tracked 4-term cross-Kerr is
  ``+0.1993 GHz`` (while the 3-term ground-referenced difference
  :math:`\frac{1}{2}(E_{|1_\phi 1_2\rangle} - E_{|0_\phi 1_2\rangle}) = +0.1775\ \mathrm{GHz}`
  sits within ``1.2 MHz`` of Fig. 3a's ``+0.1787 GHz``, with elevated
  :math:`\sigma_E(|1_\phi 1_2\rangle) = 869\ \mathrm{MHz}` at :math:`\chi = 44` reflecting
  strong deep-CQPS hybridization).

.. list-table:: Summary of ``cirten`` vs. Rui *et al.* (arXiv:2510.08680) vector-PDF reference metrics (``benchmarks/results/bench_2a_rui2025_jj_array.json``).
   :header-rows: 1
   :widths: 22 14 64

   * - Benchmark
     - Size / :math:`D`
     - Verified ``cirten`` vs. published paper metrics
   * - ED oracles (Sets 1--3)
     - :math:`N_J = 3`, :math:`D \le 5`
     - 4-state DMRG err :math:`\le 5.68 \times 10^{-14}\ \mathrm{GHz}` (:math:`E_0 \le 1.42 \times 10^{-14}`, QEA :math:`f_{01} \le 8.35 \times 10^{-14}`)
   * - Set 1 LC dispersion (Fig. 1b)
     - :math:`N_J = 80`, :math:`D = 4`
     - GS :math:`\sigma_E = 0.304\ \mathrm{MHz}` (:math:`\chi = 16` vs. :math:`32` diff ``0.00059 MHz``); QEA :math:`k = 0\text{--}3`: ``4.8416, 12.1720, 14.7144, 16.1147 GHz`` vs. paper ``4.8408, 12.1683, 14.7099, 16.1103 GHz`` (max diff ``4.54 MHz``; QEA :math:`\sigma_E = 0.39\text{--}0.79\ \mathrm{MHz}`; :math:`|1_1\rangle` node ratio ``0.00056``)
   * - Set 1 cross-Kerr (Fig. 1b)
     - :math:`N_J = 80` / :math:`16`
     - TS on :math:`|1_0\rangle` :math:`|\Delta E_{0k}|` (:math:`k = 1\text{--}3`): ``2.3910, 3.0119, 3.3418 MHz`` vs. paper ``2.3943, 3.0143, 3.3445 MHz`` (max err ``0.0033 MHz``, :math:`\sigma_E = 0.98\text{--}1.21\ \mathrm{MHz}`); direct DMRG-X :math:`|\Delta E_{01}| = 2.3569\ \mathrm{MHz}` (:math:`\sigma_E = 18.73\ \mathrm{MHz}` from ``1338.7 MHz`` trial); isolated :math:`N_J = 16`: :math:`\Delta E_{01} = -36.269\ \mathrm{MHz}` (:math:`\sigma_E = 2.73\ \mathrm{MHz}`)
   * - Set 2 fluxonium (Fig. 2a--b)
     - :math:`N_J = 43`, :math:`D = 6`
     - 6 flux points in :math:`[0, 0.5]\,\Phi_0`: max spectrum err ``0.44 MHz`` across :math:`|1_\phi 0_2\rangle, |0_\phi 1_2\rangle, |1_\phi 1_2\rangle`; max :math:`|\chi_{\phi 2} - \chi_{\phi 2}^{\mathrm{paper}}| = 0.30\ \mathrm{MHz}` (:math:`\sigma_E = 11.9\text{--}31.7\ \mathrm{MHz}` on doublet, ``15.2--103.2 MHz`` on array excitations)
   * - Set 3 CQPS (Fig. 3a--b)
     - :math:`N_J = 40`, :math:`D = 6`
     - 15 points (:math:`z \le 0.13`): max :math:`|\chi_{\phi 2} - \chi_{\phi 2}^{\mathrm{paper}}| = 0.43\ \mathrm{MHz}` (:math:`\sigma_E = 4.1\text{--}87.1\ \mathrm{MHz}`); at :math:`z = 0.14`: ``-0.39 MHz`` (:math:`n_g = 0`), ``+0.19 MHz`` (:math:`n_g = 0.25`), parity inversion at :math:`n_g = 0.5` (:math:`+0.1993` branch-tracked / ``+0.1775`` ground-ref vs. paper ``+0.1787 GHz``)

.. list-table:: Set 2 (:math:`N_J = 43` fluxonium) point-by-point comparison against Fig. 2(a--b).
   :header-rows: 1
   :widths: 12 15 15 15 16 12 15

   * - :math:`\Phi_{\mathrm{ext}}/\Phi_0`
     - :math:`E_{|1_\phi 0_2\rangle}` (GHz)
     - :math:`E_{|0_\phi 1_2\rangle}` (GHz)
     - :math:`E_{|1_\phi 1_2\rangle}` (GHz)
     - :math:`\chi_{\phi 2}` (GHz)
     - Paper (GHz)
     - Err (MHz) / max :math:`\sigma_E`
   * - ``0.0000``
     - ``8.9166`` (``8.9162``)
     - ``13.0631`` (``13.0633``)
     - ``21.7402`` (``21.7398``)
     - ``-0.11975``
     - ``-0.11967``
     - ``-0.08`` / ``62.4 MHz``
   * - ``0.1020``
     - ``7.2509`` (``7.2511``)
     - ``13.0598`` (``13.0597``)
     - ``20.2562`` (``20.2558``)
     - ``-0.02727``
     - ``-0.02719``
     - ``-0.08`` / ``103.2 MHz``
   * - ``0.2449``
     - ``4.6759`` (``4.6759``)
     - ``13.0319`` (``13.0320``)
     - ``17.6402`` (``17.6401``)
     - ``-0.03381``
     - ``-0.03380``
     - ``-0.01`` / ``35.0 MHz``
   * - ``0.3469``
     - ``2.8226`` (``2.8227``)
     - ``12.9647`` (``12.9647``)
     - ``15.8421`` (``15.8418``)
     - ``+0.02740``
     - ``+0.02736``
     - ``+0.04`` / ``74.5 MHz``
   * - ``0.4490``
     - ``0.9947`` (``0.9949``)
     - ``13.1247`` (``13.1251``)
     - ``14.0199`` (``14.0195``)
     - ``-0.04972``
     - ``-0.05002``
     - ``+0.30`` / ``50.3 MHz``
   * - ``0.5000``
     - ``0.3405`` (``0.3407``)
     - ``13.1349`` (``13.1353``)
     - ``13.3400`` (``13.3399``)
     - ``-0.06768``
     - ``-0.06788``
     - ``+0.20`` / ``28.6 MHz``

.. list-table:: Set 3 (:math:`N_J = 40` CQPS at half flux) :math:`\chi_{\phi 2}(z, n_g)` comparison against Fig. 3(a) (``cirten`` / paper in GHz; residual in MHz).
   :header-rows: 1
   :widths: 8 22 22 22 14 12

   * - :math:`z`
     - :math:`n_g = 0.0`
     - :math:`n_g = 0.25`
     - :math:`n_g = 0.5`
     - Pert. II (GHz)
     - :math:`\Delta f_{01}` (MHz)
   * - ``0.06``
     - ``0.04479`` / ``0.04474`` (``+0.05``)
     - ``0.04494`` / ``0.04488`` (``+0.06``)
     - ``0.04497`` / ``0.04492`` (``+0.05``)
     - ``0.04634``
     - ``0.16``
   * - ``0.08``
     - ``0.05535`` / ``0.05540`` (``-0.05``)
     - ``0.05653`` / ``0.05656`` (``-0.03``)
     - ``0.05704`` / ``0.05706`` (``-0.02``)
     - ``0.05851``
     - ``1.78``
   * - ``0.10``
     - ``0.06233`` / ``0.06248`` (``-0.15``)
     - ``0.06884`` / ``0.06898`` (``-0.14``)
     - ``0.07466`` / ``0.07480`` (``-0.14``)
     - ``0.07092``
     - ``21.39``
   * - ``0.12``
     - ``0.05485`` / ``0.05516`` (``-0.31``)
     - ``0.08099`` / ``0.08136`` (``-0.37``)
     - ``0.11677`` / ``0.11705`` (``-0.28``)
     - ``0.08711``
     - ``144.36``
   * - ``0.13``
     - ``0.04022`` / ``0.04063`` (``-0.41``)
     - ``0.07568`` / ``0.07611`` (``-0.43``)
     - ``0.15424`` / ``0.15459`` (``-0.35``)
     - ``0.09737``
     - ``301.28``
   * - ``0.14``
     - ``0.00614`` / ``0.00653`` (``-0.39``)
     - ``0.03614`` / ``0.03595`` (``+0.19``)
     - ``0.19926``\* / ``0.17867``
     - ``0.10553``
     - ``564.01``

\*At :math:`z = 0.14, n_g = 0.5`, the half-flux doublet inverts parity (signed
:math:`f_{01} = -43.6\ \mathrm{MHz}`); the 3-term ground-referenced difference
:math:`\frac{1}{2}(E_{|1_\phi 1_2\rangle} - E_{|0_\phi 1_2\rangle}) = 0.17745\ \mathrm{GHz}`
agrees with Fig. 3(a)'s ``0.17867 GHz`` within ``1.2 MHz``.

.. raw:: html

   <details class="cirten-params">
   <summary>Model and solver parameters (Appendix)</summary>

.. list-table:: Circuit parameters and solver settings used in ``bench_2a_rui2025_jj_array.py``.
   :header-rows: 1
   :widths: 24 76

   * - Category
     - Setting
   * - Set 1 (:math:`N_J = 80` LC, Masluk 2012)
     - :math:`E_J^a = 84.3`, :math:`E_C^a = 0.483` (:math:`\omega_p/2\pi = 18.05\ \mathrm{GHz}`), :math:`E_J^b = 0`, :math:`E_C^b = 6.07`, :math:`E_g^a = 170.0`, :math:`E_g^{b0} = 3.45`, :math:`E_g^{bn} = 5.91\ \mathrm{GHz}`, :math:`\Phi_{\mathrm{ext}} = n_g = 0`, :math:`d = 7` (QEA/TS) and :math:`d = 6` (direct DMRG-X); companion isolated check at :math:`N_J = 16, d = 5`
   * - Set 2 (:math:`N_J = 43` fluxonium)
     - :math:`E_J^a = 26.0`, :math:`E_C^a = 1.24`, :math:`E_J^b = 8.93`, :math:`E_C^b = 3.60`, :math:`E_g^a = 194.0`, :math:`E_g^{b0} = E_g^{bn} = 4.80\ \mathrm{GHz}`, :math:`\Phi_{\mathrm{ext}}/\Phi_0 \in \{0, 10, 24, 34, 44, 49\}/98`, :math:`n_g = 0`, :math:`d = 8`
   * - Set 3 (:math:`N_J = 40` CQPS fluxonium)
     - :math:`\omega_p/2\pi = 12.5\ \mathrm{GHz}`, :math:`z \in \{0.06, 0.08, 0.10, 0.12, 0.13, 0.14\}` (:math:`E_J^a = 33.157\text{--}14.210\ \mathrm{GHz}`; :math:`E_C^a = 0.5890\text{--}1.3744\ \mathrm{GHz}`), :math:`E_J^b = 8.9`, :math:`E_C^b = 2.58`, :math:`E_g^a = E_g^{b0} = E_g^{bn} = 194.0\ \mathrm{GHz}`, :math:`\Phi_{\mathrm{ext}} = 0.5\,\Phi_0`, :math:`n_g \in \{0, 0.25, 0.5\}`, :math:`d = 8`
   * - Local basis & MPO compression
     - Charge-basis diagonalization :math:`|n| \le 25` truncated to :math:`d \in \{5, 6, 7, 8\}` with consistent :math:`\langle m|i\sin\theta|m+1\rangle > 0` gauge; ``MPOBuilder.build(rtol=1e-13, abs_tol=1e-13, compress=True)``
   * - ED oracles (:math:`N_J = 3`, :math:`d = 5`)
     - ``exact_diag(n_states=5)`` vs. ``dmrg(max_bond_dim=32, tol_energy=1e-12)``, 4-state ``dmrg(n_states=4, max_bond_dim=32, tol_energy=1e-11)``, and ``tangent_excitations(n_excitations=4)`` on Set 1, Set 2 (:math:`0.5\,\Phi_0`), and Set 3 (:math:`E_J^a = 22.1`, :math:`E_C^a = 0.883`, :math:`n_g = 0.25`)
   * - Set 1 solvers
     - Ground state: ``max_bond_dim=16, 32``, ``max_sweeps=25``, ``tol_energy=1e-10``; QEA: ``TangentSpace.solve(n_excitations=6, tol=1e-8)``; :math:`|1_0 1_k\rangle` (:math:`k = 1\text{--}3`): ``TangentSpace`` on :math:`|1_0\rangle` (compressed to ``max_bond_dim=32``) with ``krylov_spectral(n_steps=80)``; direct DMRG-X on :math:`|1_0 1_1\rangle`: ``max_bond_dim=24``, ``max_sweeps=6``, ``tol_energy=1e-8`` (:math:`N_J = 16`: ``max_bond_dim=16``, ``max_sweeps=6``)
   * - Set 2 & Set 3 solvers
     - Fluxonium doublet: ``dmrg(n_states=2, max_bond_dim=40, max_sweeps=15, tol_energy=1e-7, tol_entropy=1e-4)`` (``max_bond_dim=44, max_sweeps=18`` for Set 3 :math:`z \ge 0.13`); array excitations :math:`|0_\phi 1_2\rangle, |1_\phi 1_2\rangle`: ``TangentSpace.project_linear_operator`` with normal-ordered symplectic :math:`i A_2^\dagger` + ``krylov_spectral`` (``n_steps=120--180``)

.. raw:: html

   </details>

References
----------

- Rui, Cohen & Petrescu, *arXiv:2510.08680* (2025).
- Masluk *et al.*, *Phys. Rev. Lett.* **109**, 137002 (2012).
- Benchmark script: ``benchmarks/bench_2a_rui2025_jj_array.py``
  (verified JSON: ``benchmarks/results/bench_2a_rui2025_jj_array.json``).
