1D Transverse-Field Ising Model & CFT Central Charge
====================================================

Motivation
----------

The 1D open-boundary transverse-field Ising model (TFIM) spans three canonical many-body
regimes as a function of the transverse field :math:`g`: a gapped ferromagnetic phase
(:math:`g < 1`) with an exponentially small parity-tunneling splitting, a gapless critical
point (:math:`g = 1`) governed by the :math:`c = 1/2` Ising conformal field theory (CFT),
and a gapped paramagnetic phase (:math:`g > 1`). An exact Jordan--Wigner mapping onto free
fermions yields machine-precision ground energies, excitation gaps, static two-point
correlators (via Wick's theorem and Pfaffian/determinant contractions), and unequal-time
dynamical spectral functions :math:`S^{xx}(k, \omega)` up to :math:`L = 100`
(Hilbert-space dimension :math:`2^{100}`), certifying ``cirten``'s density matrix
renormalization group (DMRG) ground states, quasiparticle excitation ansatz (QEA) gaps,
critical entanglement scaling, :func:`~cirten.correlator`, and real-time time-dependent
variational principle (TDVP) :func:`~cirten.spectral_function` far beyond exact
diagonalization (ED).

System and Hamiltonian
----------------------

On an open chain of :math:`L` spin-:math:`1/2` sites with ferromagnetic exchange
:math:`J = 1` and transverse field :math:`g`, the Hamiltonian is

.. math::

   H = -\sum_{i=0}^{L-2} Z_i Z_{i+1} - g \sum_{i=0}^{L-1} X_i,

where :math:`Z_i, X_i` are Pauli operators and :math:`\mathbb{Z}_2` parity
:math:`P = \prod_{i=0}^{L-1} X_i` commutes with :math:`H`. We benchmark two regimes:
small-chain validation at :math:`L = 10` across all three phases
(:math:`g \in \{0.5, 1.0, 1.5\}`), and critical scaling at :math:`g = 1.0` for
:math:`L \in \{32, 64, 100\}` across increasing matrix product state (MPS) bond dimensions
``max_bond_dim`` (:math:`\chi`). At criticality, open-boundary CFT predicts
Calabrese--Cardy entanglement scaling across bond :math:`\ell`:

.. math::

   S(\ell) = \frac{c}{6} \ln\!\left(\frac{2L}{\pi} \sin\frac{\pi \ell}{L}\right) + s_0,

with exact central charge :math:`c = 1/2` and non-universal constant :math:`s_0`.

Method
------

- **Built-in cirten capabilities:** Spin-:math:`1/2` sites use :meth:`~cirten.Site.spin`,
  and the open-boundary matrix product operator (MPO) is built with
  :class:`~cirten.MPOBuilder` via :meth:`~cirten.MPOBuilder.add_bilinear`
  (:math:`-Z_i Z_{i+1}`) and :meth:`~cirten.MPOBuilder.add_local` (:math:`-g X_i`).
  Ground states use :func:`~cirten.dmrg` with default 1-site strictly single-site
  subspace expansion (3S) and exact energy standard deviation
  :math:`\sigma_E = \sqrt{\langle H^2 \rangle - \langle H \rangle^2}` certified on every
  result. Lowest excitation gaps use :func:`~cirten.tangent_excitations` (finite-MPS QEA).
  At :math:`L = 10`, :func:`~cirten.exact_diag` cross-checks the identical MPO; at
  criticality, :func:`~cirten.entanglement_entropy` evaluates :math:`S(\ell)` on every
  bond and :func:`~cirten.correlator` computes static bulk two-point correlators
  :math:`\langle X_i X_j \rangle_c` and :math:`\langle Z_i Z_j \rangle` at :math:`L = 100`.
  At :math:`L = 32` (:math:`g = 1.0` and :math:`g = 1.5`), :func:`~cirten.spectral_function`
  evolves a center-site :math:`X_{15}` quench via TDVP and projects onto local and
  momentum-resolved probes :math:`k/\pi \in \{0, 0.25, 0.5, 0.75, 1.0\}`.
- **Benchmark-side setup:** An independent Lieb--Schultz--Mattis Jordan--Wigner oracle
  builds the :math:`L \times L` bidiagonal matrix :math:`B = g I_L + U`
  (:math:`U_{i,i+1} = 1`) and takes its SVD :math:`B = \Phi \operatorname{diag}(s) \Psi^T`,
  giving exact :math:`E_0 = -\sum_{k=1}^L s_k`, first gap :math:`\Delta = 2\min_k s_k`,
  static correlators :math:`\langle X_i X_j \rangle_c = -G_{ij} G_{ji}` and
  :math:`\langle Z_i Z_j \rangle = \det(G_{i+1:j+1,\,i:j})` (with :math:`G = \Psi \Phi^T`),
  and exact finite-chain unequal-time correlators
  :math:`C_{ij}^{xx}(t) = \sum_{k < q} M^{(i)}_{kq} M^{(j)}_{kq} e^{-2i(s_k + s_q)t}`
  (:math:`M^{(i)}_{kq} = \Phi_{ik}\Psi_{iq} - \Phi_{iq}\Psi_{ik}`). Linear regression of
  :math:`S(\ell)` against :math:`\ln[(2L/\pi)\sin(\pi\ell/L)]` over bulk cuts extracts
  :math:`c(L)`, and Richardson extrapolation :math:`c_\infty = [100\,c(100) - 64\,c(64)]/36`
  cancels the leading :math:`O(1/L)` open-boundary shift.

Results and Verification
------------------------

All checks pass in ``458.55 s`` (2 OpenMP threads). At :math:`L = 10`,
:func:`~cirten.exact_diag` verifies the MPO against Jordan--Wigner to :math:`\le 1.8\times 10^{-14}`,
while :func:`~cirten.dmrg` and :func:`~cirten.tangent_excitations` match :math:`E_0` to
:math:`\le 1.24\times 10^{-14}` and :math:`\Delta` to :math:`\le 8.44\times 10^{-15}`
absolute error across all three phases, resolving the narrow
:math:`\Delta = 1.46\times 10^{-3}` ferromagnetic tunneling splitting at :math:`g = 0.5`.
At criticality (:math:`g = 1.0`), increasing ``max_bond_dim`` (:math:`\chi`) from 16 to 64
lowers the :math:`L = 100` ground-energy error from :math:`2.32\times 10^{-7}` to
:math:`7.96\times 10^{-13}` (:math:`\sigma_E = 9.91\times 10^{-6}`), while QEA captures
the :math:`O(1/L)` critical gap to :math:`8.48\times 10^{-13}` absolute
(:math:`2.71\times 10^{-11}` relative) error. Mid-chain entropy grows logarithmically from
:math:`S_{\max} = 0.4857` (:math:`L = 32`) to :math:`0.5839` (:math:`L = 100`), yielding
:math:`c(100) = 0.5097` and Richardson-extrapolated :math:`c_\infty = 0.499982` against
exact :math:`c = 1/2` (:math:`0.0036\%` error). At :math:`L = 100`, :func:`~cirten.correlator`
matches the exact finite-chain Jordan--Wigner correlators across separations
:math:`r = 1\text{--}20` to :math:`1.50\times 10^{-10}` (:math:`\langle X_i X_j \rangle_c`)
and :math:`2.25\times 10^{-10}` (:math:`\langle Z_i Z_j \rangle`). For dynamical spectra at
:math:`L = 32` (:math:`t_{\max} = 10`, :math:`\Delta t = 0.1`), :func:`~cirten.spectral_function`
reproduces the exact finite-chain Jordan--Wigner time correlators to
:math:`1.20\times 10^{-6}` (:math:`g = 1.0`) and :math:`1.67\times 10^{-6}` (:math:`g = 1.5`),
the full spectral densities :math:`S^{xx}(k, \omega)` to :math:`1.09\times 10^{-8}` and
:math:`6.63\times 10^{-9}` with zero norm drift and ``0.0`` peak-frequency error across all
six probes, and the exact sum rule to :math:`6.87\times 10^{-9}` in the gapped paramagnetic
phase (:math:`0.14\%` at criticality due to finite-window Gaussian broadening across
:math:`\omega = 0`).

.. figure:: _figures/tfim_cft_results.svg
   :width: 100%
   :align: center

   Critical TFIM (:math:`g = 1.0`) convergence, CFT central charge, and exact dynamical
   spectral verification. **(a)** DMRG ground-energy error vs. the exact Jordan--Wigner
   oracle across ``max_bond_dim`` (:math:`\chi \in \{16, 32, 64\}`), reaching the
   :math:`\sim 10^{-13}` float64 floor by :math:`\chi = 32\text{--}64`.
   **(b)** Calabrese--Cardy fits :math:`c(L)` scale linearly in :math:`1/L` and
   Richardson-extrapolate to :math:`c_\infty = 0.499982`, reproducing exact
   :math:`c = 1/2` within :math:`0.0036\%`.
   **(c)** Local dynamical spectral density :math:`S^{xx}(\omega)` at :math:`L = 32` from
   TDVP :func:`~cirten.spectral_function` (solid curves) overlaid on the exact closed-form
   open-boundary Jordan--Wigner two-fermion continuum (open circles) at :math:`g = 1.0` and
   :math:`g = 1.5` (max spectral error :math:`\le 1.09\times 10^{-8}`, zero peak error across
   all six momentum probes).

.. list-table:: Verified metrics from ``bench_3a_tfim_cft.json`` (``max_bond_dim = 32`` at :math:`L = 10`; ``max_bond_dim = 64`` at :math:`L \ge 32`).
   :header-rows: 1
   :widths: 20 16 14 13 14 14 9

   * - Regime (:math:`L, g`)
     - :math:`E_0^{\mathrm{JW}}`
     - :math:`|E_0^{\mathrm{DMRG}} - E_0^{\mathrm{JW}}|`
     - :math:`\Delta_{\mathrm{JW}}`
     - QEA gap abs. err.
     - QEA gap rel. err.
     - :math:`c(L)`
   * - :math:`L = 10, g = 0.5` (FM)
     - ``-9.7655039579``
     - :math:`0.0`
     - ``0.00146485``
     - :math:`1.17\times 10^{-15}`
     - :math:`8.02\times 10^{-13}`
     - --
   * - :math:`L = 10, g = 1.0` (crit.)
     - ``-12.3814899997``
     - :math:`1.24\times 10^{-14}`
     - ``0.29892037``
     - :math:`4.72\times 10^{-15}`
     - :math:`1.58\times 10^{-14}`
     - --
   * - :math:`L = 10, g = 1.5` (PM)
     - ``-16.5352549468``
     - :math:`7.11\times 10^{-15}`
     - ``1.16723758``
     - :math:`8.44\times 10^{-15}`
     - :math:`7.23\times 10^{-15}`
     - --
   * - :math:`L = 32, g = 1.0`
     - ``-40.3843131612``
     - :math:`1.35\times 10^{-13}`
     - ``0.09665498``
     - :math:`7.99\times 10^{-14}`
     - :math:`8.26\times 10^{-13}`
     - ``0.5294``
   * - :math:`L = 64, g = 1.0`
     - ``-81.1259801231``
     - :math:`6.25\times 10^{-13}`
     - ``0.04870566``
     - :math:`3.48\times 10^{-15}`
     - :math:`7.14\times 10^{-14}`
     - ``0.5152``
   * - :math:`L = 100, g = 1.0`
     - ``-126.9618767397``
     - :math:`7.96\times 10^{-13}`
     - ``0.03125931``
     - :math:`8.48\times 10^{-13}`
     - :math:`2.71\times 10^{-11}`
     - ``0.5097``

.. list-table:: Static correlator (:math:`L = 100`) and TDVP dynamical spectral verification (:math:`L = 32`) against exact finite-chain Jordan--Wigner.
   :header-rows: 1
   :widths: 28 24 24 24

   * - Diagnostic
     - Regime
     - Primary metric
     - Error / certificate
   * - :func:`~cirten.correlator` (:math:`r = 1\text{--}20`)
     - :math:`L = 100, g = 1.0`
     - :math:`\langle X_{49} X_{49+r} \rangle_c`, :math:`\langle Z_{49} Z_{49+r} \rangle`
     - :math:`1.50\times 10^{-10}`, :math:`2.25\times 10^{-10}`
   * - :func:`~cirten.spectral_function` (TDVP)
     - :math:`L = 32, g = 1.0` (:math:`\chi = 48`)
     - :math:`C^{xx}(t)`, :math:`S^{xx}(k, \omega)` (6 probes)
     - :math:`1.20\times 10^{-6}`, :math:`1.09\times 10^{-8}` (0.0 peak err.)
   * - :func:`~cirten.spectral_function` (TDVP)
     - :math:`L = 32, g = 1.5` (:math:`\chi = 36`)
     - :math:`C^{xx}(t)`, :math:`S^{xx}(k, \omega)`, sum rule
     - :math:`1.67\times 10^{-6}`, :math:`6.63\times 10^{-9}`, :math:`6.87\times 10^{-9}` rel.

.. raw:: html

   <details class="cirten-params">
   <summary>Model and solver parameters (Appendix)</summary>

.. list-table:: Model, sweep, and solver settings used in ``bench_3a_tfim_cft.py``
   :header-rows: 1
   :widths: 28 72

   * - Category
     - Setting
   * - Small-chain ED & phase checks
     - :math:`L = 10`, :math:`g \in \{0.5, 1.0, 1.5\}`; :func:`~cirten.exact_diag` (``n_states=4``); :func:`~cirten.dmrg` (1-site 3S, ``max_bond_dim=32``, ``tol_energy=1e-12``); :func:`~cirten.tangent_excitations` (``n_excitations=3``)
   * - Critical scaling sweep
     - :math:`g = 1.0`, :math:`L \in \{32, 64, 100\}`, ``max_bond_dim`` :math:`\in \{16, 32, 64\}`; :func:`~cirten.dmrg` (1-site 3S, ``tol_energy=1e-11``, ``max_sweeps=40``)
   * - Critical QEA gaps
     - :func:`~cirten.tangent_excitations` (``n_excitations=2``, ``tol=1e-9``) on the ``max_bond_dim = 64`` ground state for each :math:`L \in \{32, 64, 100\}`
   * - Calabrese--Cardy fit & extrapolation
     - Linear fit of :math:`S(\ell)` over bulk cuts :math:`\lfloor L/6 \rfloor \le \ell \le L - \lfloor L/6 \rfloor`; two-point Richardson extrapolation :math:`c_\infty = [100\,c(100) - 64\,c(64)]/36`
   * - Bulk correlators (:math:`L = 100`)
     - :func:`~cirten.correlator` for :math:`\langle X_{49} X_{49+r} \rangle_c` and :math:`\langle Z_{49} Z_{49+r} \rangle` (:math:`r = 1\text{--}20`) on the ``max_bond_dim = 64`` critical ground state
   * - Dynamical spectral functions (:math:`L = 32`)
     - :func:`~cirten.spectral_function` seeded at :math:`X_{15}` with ``dt=0.1``, ``t_max=10.0``, ``freq_max=12.0``, ``n_freq=1201``, Gaussian window ``sigma_t=2.5``, ``two_site_warmup_steps=6``, ``max_bond_dim=48`` (:math:`g = 1.0`) and ``36`` (:math:`g = 1.5`), across local and :math:`k/\pi \in \{0, 0.25, 0.5, 0.75, 1.0\}` probes
   * - Runtime environment
     - Wall time ``458.55 s`` on 2 OpenMP threads (Linux x86_64)

.. raw:: html

   </details>

References
----------

- E. Lieb, T. Schultz, and D. Mattis, *Two soluble models of an antiferromagnetic
  chain*, Ann. Phys. **16**, 407--466 (1961).
- P. Calabrese and J. Cardy, *Entanglement entropy and quantum field theory*,
  J. Stat. Mech. **2004**, P06002 (2004).
- Benchmark script: ``benchmarks/bench_3a_tfim_cft.py`` (verified data:
  ``benchmarks/results/bench_3a_tfim_cft.json``).
