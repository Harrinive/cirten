Heisenberg, AKLT, and Haldane Spin Chains
=========================================

Motivation
----------

One-dimensional antiferromagnetic spin chains anchor three canonical phases of quantum
magnetism: the gapless critical :math:`S = 1/2` Heisenberg chain (Luttinger liquid,
central charge :math:`c = 1`), the frustration-free :math:`S = 1`
Affleck--Kennedy--Lieb--Tasaki (AKLT) valence-bond solid, and the gapped :math:`S = 1`
Haldane chain, a prototypical symmetry-protected topological (SPT) phase. This suite
validates ``cirten`` across critical and gapped ground-state density matrix
renormalization group (DMRG), multi-target DMRG (MTDMRG) on fourfold SPT edge
degeneracies, exact matrix product state (MPS) compression and entanglement entropy,
static bulk two-point spin correlators (:func:`~cirten.correlator`), finite-MPS
quasiparticle excitation ansatz (QEA) calculations of bulk magnon gaps, and real-time
TDVP dynamical structure factors :math:`S^{zz}(k, \omega)` (:func:`~cirten.spectral_function`)
against White and Affleck (2008).

System and Hamiltonian
----------------------

All three models live on finite open chains with unit exchange (:math:`J = 1`):

.. math::

   H_{\mathrm{Heis}} = \sum_{i=0}^{L-2} \left[ S_i^z S_{i+1}^z
   + \tfrac{1}{2}\left(S_i^+ S_{i+1}^- + S_i^- S_{i+1}^+\right) \right],
   \qquad
   H_{\mathrm{AKLT}} = \sum_{i=0}^{L-2} \left[ \mathbf{S}_i \cdot \mathbf{S}_{i+1}
   + \tfrac{1}{3}\left(\mathbf{S}_i \cdot \mathbf{S}_{i+1}\right)^2 \right].

For :math:`S = 1/2`, the Bethe ansatz fixes the thermodynamic bulk energy per bond at
:math:`e_0 = \frac{1}{4} - \ln 2 \approx -0.443147`. The :math:`S = 1` AKLT chain is
frustration-free with exact ground energy :math:`E_0 = -\frac{2}{3}(L - 1)`, fourfold
open-boundary edge degeneracy, exact MPS bond dimension ``max_bond_dim = 2``
(:math:`\chi = 2`), and bulk entanglement entropy :math:`S_{\mathrm{mid}} = \ln 2`. For
the :math:`S = 1` Haldane chain, fractionalized :math:`S = 1/2` edge spins form a
fourfold Kennedy singlet--triplet manifold inside the bulk gap :math:`\Delta_H`.
Following White and Huse (1993), the benchmark terminates each :math:`L`-site
:math:`S = 1` chain with two auxiliary :math:`S = 1/2` boundary spins at unit end
coupling :math:`J_{\mathrm{end}} = 1` (:math:`L + 2` sites total) to bind each edge mode
into a unique singlet without applying local magnetic fields.

.. figure:: _figures/heisenberg_aklt_haldane_schematic.svg
   :align: center

   Open :math:`L`-site :math:`S = 1` Haldane chain terminated by two auxiliary
   :math:`S = 1/2` boundary spins (:math:`L + 2` sites total, end coupling
   :math:`J_{\mathrm{end}} = 1`). Each auxiliary spin binds a fractionalized
   :math:`S = 1/2` edge mode into a unique singlet, lifting the fourfold Kennedy
   boundary manifold so low-lying QEA excitations expose the bulk Haldane gap
   :math:`\Delta_H`.

Method
------

- **Built-in cirten capabilities:** :meth:`~cirten.Site.spin` builds :math:`S = 1/2` and
  :math:`S = 1` local Hilbert spaces; :class:`~cirten.MPOBuilder` assembles Heisenberg
  matrix product operators (MPOs) via :meth:`~cirten.MPOBuilder.add_bilinear` and AKLT
  bond operators via :meth:`~cirten.MPOBuilder.add_string` with compression enabled. On
  the shared MPO, :func:`~cirten.exact_diag` supplies the :math:`L = 10` :math:`S = 1/2`
  exact-diagonalization (ED) oracle; :func:`~cirten.dmrg` (default 1-site strictly
  single-site subspace expansion, 3S) solves ground states and resolves the fourfold AKLT
  edge manifold via MTDMRG; :func:`~cirten.tangent_excitations` extracts the Haldane
  magnon gap with certified energy standard deviation
  :math:`\sigma_E = \sqrt{\langle H^2 \rangle - \langle H \rangle^2}`. AKLT compression
  and entropy checks use :meth:`~cirten.MPS.compress`, :meth:`~cirten.MPO.expectation`,
  and :func:`~cirten.entanglement_entropy`. Static spin-spin correlators
  :math:`\langle S_i^z S_{i+r}^z \rangle` use :func:`~cirten.correlator`, and the
  momentum-resolved spin-1 dynamical structure factor :math:`S^{zz}(k, \omega)` uses
  :func:`~cirten.spectral_function` (TDVP) seeded at the center bulk site :math:`i_0 = 20`
  of the :math:`L = 40` pinned chain.
- **Benchmark-side setup:** SVD factorization of the :math:`9 \times 9` two-site AKLT
  bond matrix produces product terms for :meth:`~cirten.MPOBuilder.add_string`.
  Open-boundary energies cancel in finite differences
  :math:`e_0 = [E_0(L_2) - E_0(L_1)] / (L_2 - L_1)`, the Haldane gap uses a
  two-point :math:`1/L^2` extrapolation
  :math:`\Delta_H = [64^2 \Delta(64) - 40^2 \Delta(40)] / (64^2 - 40^2)`, the Haldane
  correlation length :math:`\xi` is extracted from an Ornstein--Zernike fit
  :math:`\ln[\sqrt{r}\,|\langle S_i^z S_{i+r}^z \rangle|] = \mathrm{const} - r/\xi`
  over :math:`r \in [5, 18]` (White and Huse, 1993), and single-magnon peaks
  :math:`\omega(k)` across :math:`k/\pi \in \{0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}`
  are compared against White and Affleck's (2008) Table I dispersion together with the
  exact :math:`\mathrm{SU}(2)` singlet sum rule :math:`\langle G|(S^z)^2|G\rangle = 2/3`.

Results and Verification
------------------------

All checks pass in ``1228.12 s`` (2 OpenMP threads). At ``max_bond_dim = 128``
(:math:`\chi = 128`), the gapped Haldane chain matches White and Huse's bulk energy per
bond (:math:`-1.401484038`) to nine digits (:math:`6.7 \times 10^{-10}` rel. err.), while
the critical :math:`S = 1/2` chain reaches :math:`0.0064\%` relative error against the
Bethe ansatz (:math:`\sigma_E = 8.0 \times 10^{-5}` at :math:`L = 96`). On the
:math:`L = 16` AKLT chain, MTDMRG resolves all four edge states to
:math:`5.5 \times 10^{-14}`, and exact ``max_bond_dim = 2`` compression preserves
:math:`E_0 = -10` (:math:`4.8 \times 10^{-14}`) and :math:`S_{\mathrm{mid}} = \ln 2`
(:math:`2.2 \times 10^{-8}` rel. err.). In the :math:`L = 32` AKLT bulk,
:func:`~cirten.correlator` matches the exact analytical valence-bond correlation function
:math:`\frac{4}{3}(-1/3)^r` across :math:`r = 1\text{--}8` to :math:`2.64 \times 10^{-12}`.
In the :math:`L = 64` Haldane bulk, :func:`~cirten.correlator` yields an Ornstein--Zernike
correlation length :math:`\xi = 6.1925` (within :math:`2.70\%` of White and Huse's
thermodynamic value :math:`\xi = 6.03`). For the Haldane gap, White and Huse (1993)
reported :math:`\Delta_H / J = 0.41050(2)` and Todo and Kato (2001) refined it to
:math:`\Delta_H / J = 0.41048(6)`; against the higher-precision literature benchmark
:math:`\Delta_H / J = 0.41047925` used in ``bench_3b_heisenberg_aklt_haldane.py``, the
two-point :math:`1/L^2` QEA extrapolation from :math:`L = 40` and :math:`L = 64` gives
:math:`\Delta_H = 0.41396` (:math:`0.85\%` difference), reflecting finite-size
corrections beyond a two-point :math:`O(1/L^2)` scaling ansatz. Finally, real-time TDVP
:func:`~cirten.spectral_function` on the :math:`L = 40` pinned Haldane chain
(:math:`t_{\max} = 14`, :math:`\sigma_t = 5.0`, ``max_bond_dim = 96``) reproduces the
exact :math:`\mathrm{SU}(2)` singlet sum rule :math:`C^{zz}(0) = 2/3` to
:math:`1.25 \times 10^{-11}` (integrated spectral weight :math:`0.66451`, :math:`0.32\%`
rel. err.) and tracks White and Affleck's (2008) single-magnon dispersion across all seven
momenta within :math:`0.018\%\text{--}1.86\%` (:math:`\omega(\pi) = 0.4181` vs.
:math:`0.4105`, :math:`\omega(\pi/2) = 2.7155` vs. :math:`2.7160`).

.. figure:: _figures/heisenberg_aklt_haldane_results.svg
   :width: 100%
   :align: center

   Static and dynamical verification of the :math:`S = 1` AKLT and Haldane chains.
   **(a)** Two-point :math:`1/L^2` extrapolation of the spin-1 Haldane bulk magnon gap from
   finite-MPS QEA at :math:`L = 40` (:math:`0.43776`) and :math:`L = 64`
   (:math:`0.42326`, Ritz residual :math:`\sigma_E = 7.8 \times 10^{-5}`), yielding
   :math:`\Delta_H = 0.41396` within :math:`0.85\%` of :math:`0.41047925`.
   **(b)** Bulk spin-spin correlators :math:`|\langle S_i^z S_{i+r}^z \rangle|` from
   :func:`~cirten.correlator`: :math:`L = 32` AKLT matches exact :math:`\frac{4}{3}(1/3)^r`
   to :math:`2.6 \times 10^{-12}`, while :math:`L = 64` Haldane obeys Ornstein--Zernike
   decay with :math:`\xi = 6.19` vs. White & Huse's :math:`6.03`.
   **(c)** Momentum-resolved single-magnon dispersion :math:`\omega(k)/J` from TDVP
   :func:`~cirten.spectral_function` on :math:`L = 40` (filled circles) overlaid on
   White & Affleck (2008) (open squares), matching to :math:`\le 0.55\%` across
   :math:`k/\pi \in [0.35, 0.9]` and :math:`1.86\%` at the finite-size :math:`k = \pi` gap.

.. list-table:: Verified metrics from ``bench_3b_heisenberg_aklt_haldane.json`` (1228.12 s, 2 threads).
   :header-rows: 1
   :widths: 27 21 34 18

   * - Model
     - Observable
     - ``cirten`` / Oracle
     - Error
   * - :math:`S = 1/2` Heis. (:math:`L = 10`)
     - Ground :math:`E_0`
     - DMRG (``max_bond_dim=64``) vs. ED
     - :math:`6.2 \times 10^{-15}` abs.
   * - :math:`S = 1/2` Heis. (:math:`L = 64, 96`)
     - Bulk :math:`e_0`
     - ``-0.443119`` / :math:`1/4 - \ln 2 = -0.443147`
     - :math:`0.0064\%` rel.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - Ground :math:`E_0`
     - DMRG (``max_bond_dim=16``) vs. ``-10``
     - :math:`5.5 \times 10^{-14}` abs.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - 4-fold edge manifold
     - MTDMRG (``max_bond_dim=24``) vs. ``-10``
     - :math:`5.5 \times 10^{-14}` max abs.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - ``max_bond_dim=2`` compressed :math:`E_0`
     - Compressed MPS vs. ``-10``
     - :math:`4.8 \times 10^{-14}` abs.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - Bulk :math:`S_{\mathrm{mid}}` (``max_bond_dim=2``)
     - ``0.693147165`` / :math:`\ln 2 = 0.693147181`
     - :math:`2.2 \times 10^{-8}` rel.
   * - :math:`S = 1` AKLT (:math:`L = 32` bulk)
     - :func:`~cirten.correlator` (:math:`r = 1\text{--}8`)
     - MPS vs. exact :math:`\frac{4}{3}(-1/3)^r`
     - :math:`2.64 \times 10^{-12}` max abs.
   * - :math:`S = 1` Haldane (:math:`L = 40, 64`)
     - Bulk :math:`e_0`
     - ``-1.4014840389`` / ``-1.401484038`` (White & Huse)
     - :math:`6.7 \times 10^{-10}` rel.
   * - :math:`S = 1` Haldane (:math:`L = 40, 64`)
     - 2-point extrap. :math:`\Delta_H`
     - ``0.41396`` (QEA) / ``0.41047925``
     - :math:`0.85\%` rel.
   * - :math:`S = 1` Haldane (:math:`L = 64` bulk)
     - Correlation length :math:`\xi`
     - ``6.1925`` (OZ fit) / ``6.03`` (White & Huse)
     - :math:`2.70\%` rel.
   * - :math:`S = 1` Haldane (:math:`L = 40` DSF)
     - :math:`\mathrm{SU}(2)` sum rule
     - :math:`C^{zz}(0) = 0.666667`; :math:`\int S\,d\omega = 0.66451` vs. :math:`2/3`
     - :math:`1.3 \times 10^{-11}` / :math:`0.32\%`
   * - :math:`S = 1` Haldane (:math:`L = 40` DSF)
     - Dispersion :math:`\omega(k)` (7 :math:`k`)
     - TDVP vs. White & Affleck (2008) Table I
     - :math:`0.018\%\text{--}1.86\%` rel.

.. raw:: html

   <details class="cirten-params">
   <summary>Model and solver parameters (Appendix)</summary>

.. list-table:: Chain sizes, boundary constructions, and solver settings in ``bench_3b_heisenberg_aklt_haldane.py``
   :header-rows: 1
   :widths: 28 72

   * - Category
     - Setting
   * - :math:`S = 1/2` ED & Bethe bulk
     - :math:`L = 10`: :func:`~cirten.exact_diag` (``n_states=4``), :func:`~cirten.dmrg` (``max_bond_dim=64``, ``tol_energy=1e-12``). :math:`L = 64, 96`: :func:`~cirten.dmrg` (1-site 3S, ``max_bond_dim=128``, ``max_sweeps=30``, ``tol_energy=1e-10``); finite difference :math:`(E_0(96) - E_0(64))/32`
   * - :math:`S = 1` AKLT chain
     - :math:`L = 16`, two-site bond SVD cutoff ``1e-13``, ``build(compress=True)``; MTDMRG (``n_states=4``, ``multitarget=True``, ``max_bond_dim=24``, ``max_sweeps=25``); ground state (``max_bond_dim=16``, ``svd_min=1e-10``, ``tol_energy=1e-12``); compressed via ``MPS.compress(max_bond_dim=2)``; entropy measured at ``bond=7``
   * - :math:`S = 1` Haldane chain
     - :math:`L \in \{40, 64\}` bulk :math:`S = 1` sites with two auxiliary :math:`S = 1/2` boundary spins (:math:`L + 2` sites total, :math:`J_{\mathrm{end}} = 1`, no local pinning fields); :func:`~cirten.dmrg` (1-site 3S, ``max_bond_dim=128``, ``max_sweeps=30``, ``tol_energy=1e-10``); finite difference :math:`(E_0(64) - E_0(40))/24`
   * - Haldane QEA magnon gap
     - :func:`~cirten.tangent_excitations` (``n_excitations=4``, ``tol=1e-8``) at :math:`L = 40` and :math:`L = 64`; two-point :math:`1/L^2` extrapolation :math:`[64^2 \Delta(64) - 40^2 \Delta(40)]/(64^2 - 40^2)`
   * - Bulk correlators (:func:`~cirten.correlator`)
     - AKLT :math:`L = 32` compressed ``max_bond_dim = 2`` (:math:`i_0 = 12, r = 1\text{--}8`); Haldane :math:`L = 64` pinned (:math:`i_0 = 22, r = 1\text{--}20`, Ornstein--Zernike fit over :math:`r \in [5, 18]`)
   * - Haldane DSF (:func:`~cirten.spectral_function`)
     - :math:`L = 40` pinned chain (:math:`i_0 = 20`), ``dt=0.1``, ``t_max=14.0``, ``sigma_t=5.0``, ``freq_max=8.0``, ``n_freq=1601``, ``max_bond_dim=96``, ``two_site_warmup_steps=4``, 7 cosine momentum probes :math:`k/\pi \in \{1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.35\}` plus local auto-correlator
   * - Runtime environment
     - Wall time ``1228.12 s`` on 2 OpenMP threads (Linux x86_64)

.. raw:: html

   </details>

References
----------

- H. Bethe, *Zur Theorie der Metalle. I. Eigenwerte und Eigenfunktionen der linearen
  Atomkette*, Z. Phys. **71**, 205--226 (1931).
- I. Affleck, T. Kennedy, E. H. Lieb, and H. Tasaki, *Rigorous results on valence-bond
  ground states in antiferromagnets*, Phys. Rev. Lett. **59**, 799--802 (1987).
- S. R. White and D. A. Huse, *Numerical renormalization-group study of low-lying
  eigenstates of the antiferromagnetic S=1 Heisenberg chain*, Phys. Rev. B **48**,
  3844--3852 (1993).
- S. Todo and K. Kato, *Cluster Algorithms for General-S Quantum Spin Systems*,
  Phys. Rev. Lett. **87**, 047203 (2001).
- S. R. White and I. Affleck, *Spectral function for the S=1 Heisenberg antiferromagnetic
  chain*, Phys. Rev. B **77**, 134437 (2008).
- Benchmark script: ``benchmarks/bench_3b_heisenberg_aklt_haldane.py`` (verified data:
  ``benchmarks/results/bench_3b_heisenberg_aklt_haldane.json``).
