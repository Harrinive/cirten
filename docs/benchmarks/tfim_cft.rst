1D Transverse-Field Ising Model & CFT Central Charge
====================================================

Motivation
----------

The 1D open-boundary transverse-field Ising model (TFIM) spans three canonical many-body
regimes as a function of the transverse field :math:`g`: a gapped ferromagnetic phase
(:math:`g < 1`) with an exponentially small parity-tunneling splitting, a gapless critical
point (:math:`g = 1`) governed by the :math:`c = 1/2` Ising conformal field theory (CFT),
and a gapped paramagnetic phase (:math:`g > 1`). An exact Jordan--Wigner mapping onto free
fermions yields machine-precision ground energies and excitation gaps up to :math:`L = 100`
(Hilbert-space dimension :math:`2^{100}`), certifying ``cirten``'s density matrix
renormalization group (DMRG) ground states, quasiparticle excitation ansatz (QEA) gaps,
and critical entanglement scaling far beyond exact diagonalization (ED).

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
  bond.
- **Benchmark-side setup:** An independent Lieb--Schultz--Mattis Jordan--Wigner oracle
  builds the :math:`L \times L` bidiagonal matrix :math:`B = g I_L + U`
  (:math:`U_{i,i+1} = 1`) and takes its singular values :math:`\{s_k\}_{k=1}^L` via dense
  SVD, giving exact :math:`E_0 = -\sum_{k=1}^L s_k` and first gap
  :math:`\Delta = 2\min_k s_k`. Linear regression of :math:`S(\ell)` against
  :math:`\ln[(2L/\pi)\sin(\pi\ell/L)]` over bulk cuts extracts :math:`c(L)`, and
  Richardson extrapolation :math:`c_\infty = [100\,c(100) - 64\,c(64)]/36` cancels the
  leading :math:`O(1/L)` open-boundary shift.

Results and Verification
------------------------

All checks pass in ``265.2 s`` (2 OpenMP threads). At :math:`L = 10`,
:func:`~cirten.exact_diag` verifies the MPO against Jordan--Wigner to :math:`\le 2.1\times 10^{-14}`,
while :func:`~cirten.dmrg` and :func:`~cirten.tangent_excitations` match :math:`E_0` to
:math:`\le 8.88\times 10^{-15}` and :math:`\Delta` to :math:`\le 2.49\times 10^{-14}`
absolute error across all three phases, resolving the narrow
:math:`\Delta = 1.46\times 10^{-3}` ferromagnetic tunneling splitting at :math:`g = 0.5`.
At criticality (:math:`g = 1.0`), increasing ``max_bond_dim`` (:math:`\chi`) from 16 to 64
lowers the :math:`L = 100` ground-energy error from :math:`2.32\times 10^{-7}` to
:math:`8.67\times 10^{-13}` (:math:`\sigma_E = 8.42\times 10^{-6}`), while QEA captures
the :math:`O(1/L)` critical gap to :math:`3.24\times 10^{-13}` absolute
(:math:`1.04\times 10^{-11}` relative) error. Mid-chain entropy grows logarithmically from
:math:`S_{\max} = 0.4857` (:math:`L = 32`) to :math:`0.5839` (:math:`L = 100`), yielding
:math:`c(100) = 0.5097` and Richardson-extrapolated :math:`c_\infty = 0.499982` against
exact :math:`c = 1/2` (:math:`0.0036\%` error).

.. figure:: _figures/tfim_cft_results.svg
   :width: 95%
   :align: center

   Critical TFIM (:math:`g = 1.0`) convergence and CFT central charge. **(a)** DMRG
   ground-energy error vs. the exact Jordan--Wigner oracle across ``max_bond_dim``
   (:math:`\chi \in \{16, 32, 64\}`). At :math:`L = 32`, the error reaches the
   :math:`\sim 10^{-13}` double-precision floating-point floor by ``max_bond_dim = 32``
   (:math:`3.6\times 10^{-14}` vs. :math:`9.9\times 10^{-14}` at ``max_bond_dim = 64``),
   while :math:`L = 64` and :math:`L = 100` continue converging down to
   :math:`4.8\times 10^{-13}` and :math:`8.7\times 10^{-13}`, respectively.
   **(b)** Calabrese--Cardy fits :math:`c(L)` scale linearly in :math:`1/L` and
   Richardson-extrapolate to :math:`c_\infty = 0.499982`, reproducing exact
   :math:`c = 1/2` within :math:`0.0036\%`.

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
     - :math:`3.55\times 10^{-15}`
     - ``0.00146485``
     - :math:`1.20\times 10^{-14}`
     - :math:`8.20\times 10^{-12}`
     - --
   * - :math:`L = 10, g = 1.0` (crit.)
     - ``-12.3814899997``
     - :math:`8.88\times 10^{-15}`
     - ``0.29892037``
     - :math:`2.49\times 10^{-14}`
     - :math:`8.34\times 10^{-14}`
     - --
   * - :math:`L = 10, g = 1.5` (PM)
     - ``-16.5352549468``
     - :math:`3.55\times 10^{-15}`
     - ``1.16723758``
     - :math:`2.00\times 10^{-15}`
     - :math:`1.71\times 10^{-15}`
     - --
   * - :math:`L = 32, g = 1.0`
     - ``-40.3843131612``
     - :math:`9.95\times 10^{-14}`
     - ``0.09665498``
     - :math:`5.77\times 10^{-14}`
     - :math:`5.97\times 10^{-13}`
     - ``0.5294``
   * - :math:`L = 64, g = 1.0`
     - ``-81.1259801231``
     - :math:`4.83\times 10^{-13}`
     - ``0.04870566``
     - :math:`5.16\times 10^{-13}`
     - :math:`1.06\times 10^{-11}`
     - ``0.5152``
   * - :math:`L = 100, g = 1.0`
     - ``-126.9618767397``
     - :math:`8.67\times 10^{-13}`
     - ``0.03125931``
     - :math:`3.24\times 10^{-13}`
     - :math:`1.04\times 10^{-11}`
     - ``0.5097``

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
   * - Runtime environment
     - Wall time ``265.2 s`` on 2 OpenMP threads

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
