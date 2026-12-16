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
degeneracies, exact matrix product state (MPS) compression and entanglement entropy, and
finite-MPS quasiparticle excitation ansatz (QEA) calculations of bulk magnon gaps.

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
   :width: 88%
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
  and :func:`~cirten.entanglement_entropy`.
- **Benchmark-side setup:** SVD factorization of the :math:`9 \times 9` two-site AKLT
  bond matrix produces product terms for :meth:`~cirten.MPOBuilder.add_string`.
  Open-boundary energies cancel in finite differences
  :math:`e_0 = [E_0(L_2) - E_0(L_1)] / (L_2 - L_1)`, and the Haldane gap uses a
  two-point :math:`1/L^2` extrapolation
  :math:`\Delta_H = [64^2 \Delta(64) - 40^2 \Delta(40)] / (64^2 - 40^2)` compared against
  exact Bethe-ansatz, AKLT, and published Haldane-chain reference values.

Results and Verification
------------------------

All checks pass in ``859.83 s`` (2 OpenMP threads). At ``max_bond_dim = 128``
(:math:`\chi = 128`), the gapped Haldane chain matches White and Huse's bulk energy per
bond (:math:`-1.401484038`) to nine digits (:math:`6.7 \times 10^{-10}` rel. err.), while
the critical :math:`S = 1/2` chain reaches :math:`0.0064\%` relative error against the
Bethe ansatz (:math:`\sigma_E = 8.0 \times 10^{-5}` at :math:`L = 96`). On the
:math:`L = 16` AKLT chain, MTDMRG resolves all four edge states to
:math:`4.3 \times 10^{-14}`, and exact ``max_bond_dim = 2`` compression preserves
:math:`E_0 = -10` (:math:`5.3 \times 10^{-14}`) and :math:`S_{\mathrm{mid}} = \ln 2`
(:math:`2.2 \times 10^{-8}` rel. err.). For the Haldane gap, White and Huse (1993)
reported :math:`\Delta_H / J = 0.41050(2)` and Todo and Kato (2001) refined it to
:math:`\Delta_H / J = 0.41048(6)`; against the higher-precision literature benchmark
:math:`\Delta_H / J = 0.41047925` used in ``bench_3b_heisenberg_aklt_haldane.py``, the
two-point :math:`1/L^2` QEA extrapolation from :math:`L = 40` and :math:`L = 64` gives
:math:`\Delta_H = 0.41396` (:math:`0.85\%` difference), reflecting finite-size
corrections beyond a two-point :math:`O(1/L^2)` scaling ansatz.

.. figure:: _figures/heisenberg_aklt_haldane_results.svg
   :width: 88%
   :align: center

   Two-point :math:`1/L^2` extrapolation of the spin-1 Haldane bulk magnon gap from
   finite-MPS QEA at :math:`L = 40` (:math:`0.43776`) and :math:`L = 64`
   (:math:`0.42326`, Ritz residual :math:`\sigma_E = 7.8 \times 10^{-5}`). The
   extrapolated value :math:`\Delta_H = 0.41396` lies within :math:`0.85\%` of the
   high-precision thermodynamic reference :math:`0.41047925` (White & Huse 1993:
   :math:`0.41050(2)`; Todo & Kato 2001: :math:`0.41048(6)`).

.. list-table:: Verified metrics from ``bench_3b_heisenberg_aklt_haldane.json`` (859.83 s, 2 threads).
   :header-rows: 1
   :widths: 27 21 34 18

   * - Model
     - Observable
     - ``cirten`` / Oracle
     - Error
   * - :math:`S = 1/2` Heis. (:math:`L = 10`)
     - Ground :math:`E_0`
     - DMRG (``max_bond_dim=64``) vs. ED
     - :math:`2.7 \times 10^{-15}` abs.
   * - :math:`S = 1/2` Heis. (:math:`L = 64, 96`)
     - Bulk :math:`e_0`
     - ``-0.443119`` / :math:`1/4 - \ln 2 = -0.443147`
     - :math:`0.0064\%` rel.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - Ground :math:`E_0`
     - DMRG (``max_bond_dim=16``) vs. ``-10``
     - :math:`4.8 \times 10^{-14}` abs.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - 4-fold edge manifold
     - MTDMRG (``max_bond_dim=24``) vs. ``-10``
     - :math:`4.3 \times 10^{-14}` max abs.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - ``max_bond_dim=2`` compressed :math:`E_0`
     - Compressed MPS vs. ``-10``
     - :math:`5.3 \times 10^{-14}` abs.
   * - :math:`S = 1` AKLT (:math:`L = 16`)
     - Bulk :math:`S_{\mathrm{mid}}` (``max_bond_dim=2``)
     - ``0.693147165`` / :math:`\ln 2 = 0.693147181`
     - :math:`2.2 \times 10^{-8}` rel.
   * - :math:`S = 1` Haldane (:math:`L = 40, 64`)
     - Bulk :math:`e_0`
     - ``-1.4014840389`` / ``-1.401484038`` (White & Huse)
     - :math:`6.7 \times 10^{-10}` rel.
   * - :math:`S = 1` Haldane (:math:`L = 40, 64`)
     - 2-point extrap. :math:`\Delta_H`
     - ``0.41396`` (QEA) / ``0.41047925``
     - :math:`0.85\%` rel.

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
   * - Runtime environment
     - Wall time ``859.83 s`` on 2 OpenMP threads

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
- Benchmark script: ``benchmarks/bench_3b_heisenberg_aklt_haldane.py`` (verified data:
  ``benchmarks/results/bench_3b_heisenberg_aklt_haldane.json``).
