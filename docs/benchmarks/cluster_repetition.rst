1D Repetition and Cluster-State Stabilizer Codes
================================================

Motivation
----------

Stabilizer codes and symmetry-protected topological (SPT) spin chains test two
essential quantum error correction (QEC) capabilities: multi-body Pauli-string matrix
product operators (MPOs) beyond pairwise couplings, and unbiased resolution of exact
logical or edge-mode degeneracies. This benchmark verifies ``cirten`` on
:meth:`~cirten.MPOBuilder.add_string`, multi-target density matrix renormalization group
(MTDMRG) subspace resolution, non-local SPT string order, and perturbed excitation gaps
via the quasiparticle excitation ansatz (QEA).

System and Hamiltonian
----------------------

We study two open-boundary 1D spin-:math:`1/2` stabilizer chains of length :math:`L`: the
repetition code under a transverse field :math:`h_x` and the cluster-state SPT code under
a longitudinal field :math:`h_z`,

.. math::

   H_{\mathrm{rep}}(h_x) = -\sum_{i=0}^{L-2} Z_i Z_{i+1} - h_x \sum_{i=0}^{L-1} X_i,
   \qquad
   H_{\mathrm{cl}}(h_z) = -\sum_{i=1}^{L-2} Z_{i-1} X_i Z_{i+1} - h_z \sum_{i=0}^{L-1} Z_i.

At :math:`h_x = 0`, :math:`H_{\mathrm{rep}}` hosts a 2-fold logical subspace
(:math:`\lvert 0\dots 0\rangle`, :math:`\lvert 1\dots 1\rangle`) at :math:`E_0 = -(L - 1)`.
At :math:`h_z = 0`, bulk stabilizers :math:`K_i = Z_{i-1} X_i Z_{i+1}`
(:math:`1 \le i \le L - 2`) leave unpinned edge spins :math:`q_0, q_{L-1}` and a 4-fold
SPT degeneracy at :math:`E_0 = -(L - 2)`. Adding boundary pinning stabilizers
:math:`-X_0 Z_1 - Z_{L-2} X_{L-1}` defines :math:`H_{\mathrm{cl}}^{\mathrm{pin}}(h_z)`
with a unique cluster ground state (:math:`E_0 = -L` at :math:`h_z = 0`), mid-chain
entanglement entropy :math:`S_{\mathrm{mid}} = \ln 2`, and unit odd-stabilizer string
order (where interior :math:`Z_{2k}^2 = I` cancel):

.. math::

   \mathcal{O}_{\mathrm{str}}
   = \prod_{k=0}^{(L-4)/2} K_{2k+1}
   = Z_0 \left(\prod_{k=0}^{(L-4)/2} X_{2k+1}\right) Z_{L-2}.

.. figure:: _figures/cluster_repetition_schematic.svg
   :width: 88%
   :align: center

   **(a)** 1D repetition code with two-body stabilizers :math:`-Z_i Z_{i+1}`, hosting a
   two-fold logical subspace at :math:`h_x = 0`. **(b)** 1D cluster-state chain with
   three-body bulk stabilizers :math:`-Z_{i-1} X_i Z_{i+1}` and edge spins
   :math:`q_0, q_{L-1}` yielding a four-fold SPT degeneracy under open boundaries; adding
   the boundary pinning stabilizers :math:`-X_0 Z_1` and :math:`-Z_{L-2} X_{L-1}` selects
   a unique cluster ground state with :math:`S_{\mathrm{mid}} = \ln 2` and string order
   :math:`\langle \mathcal{O}_{\mathrm{str}} \rangle = 1`.

Method
------

- **Built-in cirten capabilities:** Spin-:math:`1/2` sites (:meth:`~cirten.Site.spin`) and
  all 2-, 3-, boundary, and 11-body Pauli-string MPOs are built via
  :class:`~cirten.MPOBuilder`, :meth:`~cirten.MPOBuilder.add_string`,
  :meth:`~cirten.MPOBuilder.add_local`, and compressed MPO construction. Spectra use
  :func:`~cirten.dmrg` (default 1-site strictly single-site subspace expansion, 3S) in
  multi-target excited-state DMRG (MTDMRG-X), MTDMRG, and ground-state modes, with exact
  energy standard deviation :math:`\sigma_E = \sqrt{\langle H^2 \rangle - \langle H \rangle^2}`
  certified on the perturbed ground state. Perturbed excitations use
  :func:`~cirten.tangent_excitations` (finite-MPS QEA); small chains are cross-checked on
  the identical MPO via :func:`~cirten.exact_diag` (ED); entanglement and string order use
  :func:`~cirten.entanglement_entropy` and :func:`~cirten.expectation`.
- **Benchmark-side setup:** Analytical stabilizer energies (:math:`-(L - 1)`,
  :math:`-(L - 2)`, :math:`-L`), :math:`S_{\mathrm{mid}} = \ln 2`, and
  :math:`\langle \mathcal{O}_{\mathrm{str}} \rangle = 1` provide exact unperturbed
  checks. Under the cluster unitary :math:`U_{\mathrm{CZ}} = \prod_{i=0}^{L-2} \mathrm{CZ}_{i,i+1}`,
  the stabilizers map to :math:`K_i \mapsto X_i` while :math:`Z_i \mapsto Z_i` acts as an
  effective transverse field, decoupling :math:`H_{\mathrm{cl}}^{\mathrm{pin}}(h_z)` into
  :math:`-\sum_i (X_i + h_z Z_i)` with exact bulk gap
  :math:`\Delta_{\mathrm{exact}} = 2\sqrt{1 + h_z^2}`.

Results and Verification
------------------------

All checks pass in ``3.88 s`` (1 OpenMP thread). The suite separates exact-stabilizer
sanity checks from non-trivial perturbed-field verifications:

- **Exact-stabilizer sanity checks (commuting fixed points):** At :math:`h_x = 0`,
  MTDMRG-X resolves the 2-fold :math:`L = 16` repetition-code subspace (exact bond
  dimension 1) to :math:`1.24 \times 10^{-14}`. At :math:`h_z = 0`, MTDMRG resolves the
  4-fold open-boundary-condition (OBC) cluster degeneracy (:math:`L = 10`) to
  :math:`1.15 \times 10^{-14}` (vs. ED :math:`7.99 \times 10^{-15}`), and on the pinned
  :math:`L = 20` chain (exact bond dimension 2) DMRG reproduces :math:`E_0 = -20` to
  :math:`7.11 \times 10^{-15}`, :math:`S_{\mathrm{mid}} = \ln 2` to 16 digits, and
  11-body string order :math:`\langle \mathcal{O}_{\mathrm{str}} \rangle = 1.0`.
- **Non-trivial perturbed checks (non-commuting fields):** Under :math:`h_x = 0.2`,
  MTDMRG matches :func:`~cirten.exact_diag` for the lowest four states of the
  :math:`L = 8` repetition code to :math:`5.33 \times 10^{-15}`. Under :math:`h_z = 0.25`,
  DMRG matches ED on the :math:`L = 8` OBC cluster chain to :math:`1.78 \times 10^{-15}`,
  and on the pinned :math:`L = 20` chain (:math:`\sigma_E < 10^{-9}`), QEA resolves the
  perturbed transverse-field duality gap :math:`2.061552812808822` against exact
  :math:`2\sqrt{1 + 0.25^2}` to :math:`7.99 \times 10^{-15}`.

.. list-table:: Verified metrics from ``bench_4a_cluster_repetition.json`` (3.88 s, 1 thread), grouped into exact-stabilizer sanity checks and perturbed-field verifications.
   :header-rows: 1
   :widths: 32 20 28 20

   * - Model & regime
     - Quantity
     - ``cirten`` / oracle
     - Max abs. error
   * - Repetition, :math:`L=16, h_x=0` (stabilizer)
     - 2-fold logical :math:`E_0`
     - MTDMRG-X vs. :math:`-15`
     - :math:`1.24 \times 10^{-14}`
   * - Cluster OBC, :math:`L=10, h_z=0` (stabilizer)
     - 4-fold SPT :math:`E_0`
     - MTDMRG vs. :math:`-8` / ED
     - :math:`1.15 \times 10^{-14}` / :math:`7.99 \times 10^{-15}`
   * - Cluster pinned, :math:`L=20, h_z=0` (stabilizer)
     - Ground energy :math:`E_0`
     - DMRG vs. :math:`-20`
     - :math:`7.11 \times 10^{-15}`
   * - Cluster pinned, :math:`L=20, h_z=0` (stabilizer)
     - :math:`S_{\mathrm{mid}}` (bond 9)
     - ``0.6931471805599453`` / :math:`\ln 2`
     - ``0.0`` (16 digits)
   * - Cluster pinned, :math:`L=20, h_z=0` (stabilizer)
     - :math:`\langle \mathcal{O}_{\mathrm{str}} \rangle`
     - ``1.0`` / ``1.0``
     - ``0.0``
   * - Repetition, :math:`L=8, h_x=0.2` (perturbed)
     - Lowest 4 energies
     - MTDMRG vs. ED
     - :math:`5.33 \times 10^{-15}`
   * - Cluster OBC, :math:`L=8, h_z=0.25` (perturbed)
     - Ground energy :math:`E_0`
     - DMRG vs. ED
     - :math:`1.78 \times 10^{-15}`
   * - Cluster pinned, :math:`L=20, h_z=0.25` (perturbed)
     - Excitation gap :math:`\Delta`
     - ``2.061552812808822`` / :math:`2\sqrt{1+0.25^2}`
     - :math:`7.99 \times 10^{-15}`

.. raw:: html

   <details class="cirten-params">
   <summary>Model and solver parameters (Appendix)</summary>

.. list-table:: Model and solver settings used in ``bench_4a_cluster_repetition.py``
   :header-rows: 1
   :widths: 28 72

   * - Category
     - Setting
   * - MPO construction
     - :meth:`~cirten.MPOBuilder.add_string` + :meth:`~cirten.MPOBuilder.add_local`, ``build(compress=True)``; 11-body string MPO :math:`Z_0 X_1 X_3 \dots X_{17} Z_{18}` built via ``add_string``
   * - Repetition code solves
     - :math:`L = 16, h_x = 0`: MTDMRG-X (``targets=[[0]*16, [1]*16]``, ``max_bond_dim=16``). :math:`L = 8, h_x = 0.2`: :func:`~cirten.exact_diag` (``n_states=4``) vs. MTDMRG (``n_states=4``, ``multitarget=True``, ``max_bond_dim=24``)
   * - Cluster OBC solves
     - :math:`L = 10, h_z = 0`: :func:`~cirten.exact_diag` (``n_states=6``) vs. MTDMRG (``n_states=4``, ``multitarget=True``, ``max_bond_dim=16``). :math:`L = 8, h_z = 0.25`: :func:`~cirten.exact_diag` (``n_states=4``) vs. :func:`~cirten.dmrg` (``max_bond_dim=24``)
   * - Pinned cluster & QEA solves
     - :math:`L = 20, h_z = 0`: :func:`~cirten.dmrg` (``max_bond_dim=16``, ``tol_energy=1e-12``), entropy at ``bond=9``. :math:`L = 20, h_z = 0.25`: :func:`~cirten.dmrg` (``max_bond_dim=32``, ``tol_energy=1e-11``, asserted :math:`\sigma_E < 10^{-9}`), :func:`~cirten.tangent_excitations` (``n_excitations=2``)
   * - Runtime environment
     - Wall time ``3.88 s`` on 1 OpenMP thread

.. raw:: html

   </details>

References
----------

- R. Raussendorf and H. J. Briegel, *A One-Way Quantum Computer*, Phys. Rev. Lett. **86**, 5188 (2001).
- W. Son, L. Amico, R. Fazio, A. Hamma, S. Pascazio, and V. Vedral, *Quantum phase transition between cluster and antiferromagnetic states*, Europhys. Lett. **95**, 50001 (2011).
- Benchmark script: ``benchmarks/bench_4a_cluster_repetition.py`` (output: ``benchmarks/results/bench_4a_cluster_repetition.json``).
