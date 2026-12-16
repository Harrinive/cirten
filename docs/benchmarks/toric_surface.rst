2D Rotated Surface Code and Toric-Code Cylinders
================================================

Motivation
----------

Two-dimensional stabilizer codes stress-test 1D tensor-network solvers: mapping a 2D qubit
lattice onto a 1D matrix product state (MPS) turns four-qubit plaquettes into multi-site
Pauli strings, while topological order resides in degenerate logical subspaces and a
subleading topological entanglement entropy :math:`\gamma = \ln 2`. This benchmark
verifies ``cirten``'s Reverse Cuthill--McKee (RCM) graph ordering, compressed four-body
matrix product operators (MPOs), multi-target density matrix renormalization group
(MTDMRG), and exact-stabilizer extraction of :math:`\gamma = \ln 2` to machine precision.

System and Hamiltonian
----------------------

**Distance-3 rotated surface code (9 data qubits, 8 stabilizers).** Spin-:math:`1/2` qubits
on a row-major :math:`3 \times 3` grid (:math:`q \in \{0,\dots,8\}`) carry four weight-4
plaquettes (:math:`X`: :math:`(0,1,3,4),(4,5,7,8)`; :math:`Z`: :math:`(1,2,4,5),(3,4,6,7)`),
four weight-2 boundary checks (:math:`X`: :math:`(1,2),(6,7)`; :math:`Z`:
:math:`(0,3),(5,8)`), and a uniform Zeeman field :math:`h_z`:

.. math::

   H_{\mathrm{surf}}(h_z) = -\sum_{p \in \mathcal{P}_X} \prod_{i \in p} X_i - \sum_{p \in \mathcal{P}_Z} \prod_{i \in p} Z_i - h_z \sum_{i=0}^{8} Z_i.

At :math:`h_z = 0`, the eight commuting stabilizers leave one logical qubit (:math:`E_0 = -8`,
exact 2-fold degeneracy, syndrome gap :math:`E_2 - E_0 = 2`); finite :math:`h_z` splits the
code space at :math:`O(h_z^3)`.

**Toric-code cylinders (14, 21, and 28 qubits).** Open-:math:`x`, periodic-:math:`y`
cylinders of length :math:`L_x = 4` and circumferences :math:`L_y \in \{2, 3, 4\}` place
:math:`N = (2 L_x - 1) L_y \in \{14, 21, 28\}` edge qubits on vertical rings
:math:`v(x, y)` and horizontal bridges :math:`h(x, y)`, with :math:`L_x L_y` vertex stars
:math:`A_v` (:math:`X`) and :math:`(L_x - 1) L_y` plaquettes :math:`B_p` (:math:`Z`;
:math:`N_{\mathrm{stab}} = N`). Since :math:`\prod_v A_v = I`, a commuting boundary
:math:`Z`-loop at :math:`x = 0` pins the logical qubit to a unique minimally entangled
state (MES):

.. math::

   H_{\mathrm{cyl}} = -\sum_{v} A_v - \sum_{p} B_p - \frac{1}{2} \prod_{y=0}^{L_y - 1} Z_{v(0, y)},

with exact :math:`E_0 = -N_{\mathrm{stab}} - 0.5` and cut entropy
:math:`S_{\mathrm{cut}}(L_y) = L_y \ln 2 - \gamma = (L_y - 1)\ln 2`.

.. figure:: _figures/toric_surface_schematic.svg
   :width: 94%
   :align: center

   **(a)** Distance-3 rotated surface code with bulk and boundary stabilizers and the
   dashed RCM 1D MPS ordering path. Vertex labels ``0``--``8`` denote each qubit's **RCM
   1D MPS site index** (permutation ``[8, 7, 6, 5, 2, 4, 3, 1, 0]``), whereas the
   stabilizer list above uses row-major :math:`3 \times 3` grid coordinates ``(0..8)``
   (for example, grid plaquette ``(0, 1, 3, 4)`` maps to RCM MPS sites ``(8, 7, 6, 5)``).
   **(b)** Open-:math:`x`, periodic-:math:`y` toric-code cylinder (:math:`L_x = 4`,
   :math:`L_y \in \{2, 3, 4\}`) with a boundary :math:`Z`-loop pin at :math:`x = 0`
   selecting the unique MES and a circumference-:math:`L_y` bipartition cut.

Method
------

- **Built-in cirten capabilities:** :func:`~cirten.order_sites` (``method="rcm"``) orders
  the 9-qubit surface-code graph into a low-bandwidth 1D path. :meth:`~cirten.Site.spin`
  and :class:`~cirten.MPOBuilder` encode all weight-2, -3, and -4 stabilizers and the
  pinning loop via :meth:`~cirten.MPOBuilder.add_string` plus Zeeman terms via
  :meth:`~cirten.MPOBuilder.add_local`, compressing the MPOs to small bond dimension
  :math:`D_{\max}`. :func:`~cirten.dmrg` resolves the surface-code logical subspace via
  MTDMRG and the toric-code cylinder ground states via two-site DMRG (certifying exact
  energy standard deviation :math:`\sigma_E = \sqrt{\langle H^2 \rangle - \langle H \rangle^2}`),
  while :func:`~cirten.exact_diag` (ED, :math:`2^9 = 512`) and
  :func:`~cirten.entanglement_entropy` verify spectra and cut entropies on the identical
  MPOs.
- **Benchmark-side setup:** Constructing the :math:`9 \times 9` surface-code co-stabilizer
  adjacency matrix, ordering cylinder qubits column-by-column across the bipartition cut,
  adding the :math:`x = 0` :math:`Z`-loop MES pin, and fitting
  :math:`S_{\mathrm{cut}}(L_y) = \alpha L_y - \gamma` against the exact
  :math:`E_0 = -N_{\mathrm{stab}} - 0.5` and :math:`\gamma = \ln 2` oracles.

Results and Verification
------------------------

All checks pass in ``9.15 s`` (4 OpenMP threads). At :math:`h_z = 0`, MTDMRG resolves both
degenerate :math:`d = 3` logical ground states (:math:`E_0 = -8`) with numerical
degeneracy residual :math:`1.78 \times 10^{-15}` (ED syndrome gap
:math:`E_2 - E_0 = 2`). Across the non-commuting Zeeman sweep
:math:`h_z \in \{0.1, 0.2, 0.35, 0.5\}`, MTDMRG matches ED to
:math:`\le 8.88 \times 10^{-15}` in :math:`E_0` and :math:`\le 1.42 \times 10^{-14}` in
the logical splitting :math:`E_1 - E_0`. On the :math:`L_x = 4` cylinders
(:math:`L_y \in \{2, 3, 4\}`: 14, 21, and 28 qubits), which form an exact-stabilizer
verification at the commuting toric-code fixed point, two-site DMRG matches
:math:`E_0 = -N_{\mathrm{stab}} - 0.5` to :math:`\le 3.20 \times 10^{-14}` and
:math:`S_{\mathrm{cut}}(L_y)` to :math:`\le 4.44 \times 10^{-16}`; linear regression
yields :math:`\alpha = 0.693147180559946` and :math:`\gamma = 0.6931471805599474` vs.
exact :math:`\ln 2 = 0.6931471805599453` (:math:`3.04 \times 10^{-15}` relative error).

.. figure:: _figures/toric_surface_results.svg
   :width: 95%
   :align: center

   **(a)** Zeeman-induced logical splitting :math:`E_1 - E_0` of the :math:`d = 3` rotated
   surface code from MTDMRG (``max_bond_dim = 32``) vs. ED (max error
   :math:`1.42 \times 10^{-14}`). The :math:`h_z = 0` point plots the numerical degeneracy
   residual (:math:`\sim 1.8 \times 10^{-15}`) rather than a finite physical splitting.
   **(b)** Exact-stabilizer cut entropy :math:`S_{\mathrm{cut}}(L_y)` on :math:`L_x = 4`
   toric-code cylinders for :math:`L_y \in \{2, 3, 4\}`; the linear intercept recovers
   :math:`-\gamma = -\ln 2` to :math:`3.04 \times 10^{-15}` relative error.

.. list-table:: Verified metrics from ``bench_4b_toric_surface.json`` for the :math:`d = 3` rotated surface code and exact-stabilizer toric-code cylinders.
   :header-rows: 1
   :widths: 30 18 26 26

   * - Configuration
     - :math:`D_{\max}` / ``max_bond_dim``
     - Target observable
     - Error vs. oracle
   * - Surface :math:`d=3` (:math:`h_z = 0`)
     - 6 / 32
     - :math:`E_0 = E_1 = -8`
     - :math:`1.78 \times 10^{-15}` (exact residual)
   * - Surface :math:`d=3` (:math:`h_z \in \{0.1,0.2,0.35,0.5\}`)
     - 6 / 32
     - :math:`E_1 - E_0 \in [0.0156, 1.0834]`
     - :math:`\le 1.42 \times 10^{-14}` (ED)
   * - Cylinder :math:`L_y = 2` (14 qubits)
     - 6 / 16
     - :math:`E_0 = -14.5`, :math:`S = \ln 2`
     - :math:`7.11 \times 10^{-15}` (:math:`E_0`), :math:`0.0` (:math:`S`)
   * - Cylinder :math:`L_y = 3` (21 qubits)
     - 8 / 32
     - :math:`E_0 = -21.5`, :math:`S = 2\ln 2`
     - :math:`1.42 \times 10^{-14}` (:math:`E_0`), :math:`2.22 \times 10^{-16}` (:math:`S`)
   * - Cylinder :math:`L_y = 4` (28 qubits)
     - 10 / 64
     - :math:`E_0 = -28.5`, :math:`S = 3\ln 2`
     - :math:`3.20 \times 10^{-14}` (:math:`E_0`), :math:`4.44 \times 10^{-16}` (:math:`S`)

.. raw:: html

   <details class="cirten-params">
   <summary>Model and solver parameters (Appendix)</summary>

.. list-table:: Graph orderings, MPO bond dimensions, and solver settings in ``bench_4b_toric_surface.py``
   :header-rows: 1
   :widths: 28 72

   * - Category
     - Setting
   * - Surface-code RCM ordering & MPO
     - :func:`~cirten.order_sites` (``method="rcm"``) yields ``[8, 7, 6, 5, 2, 4, 3, 1, 0]``; ``build(compress=True)`` gives :math:`D_{\max} = 6`
   * - Surface-code solvers
     - :func:`~cirten.dmrg` MTDMRG (``n_states=2``, ``multitarget=True``, ``max_bond_dim=32``, ``max_sweeps=30``) across :math:`h_z \in \{0.0, 0.1, 0.2, 0.35, 0.5\}`; :func:`~cirten.exact_diag` (``n_states=4`` at :math:`h_z = 0`, ``n_states=3`` for :math:`h_z > 0`)
   * - Cylinder ordering & cut
     - :math:`L_x = 4`, :math:`L_y \in \{2, 3, 4\}` ordered column-by-column (vertical ring :math:`x` then horizontal bridge :math:`x`); bipartition cut at bond :math:`3 L_y - 1 \in \{5, 8, 11\}`; ``build(compress=True)`` gives :math:`D_{\max} \in \{6, 8, 10\}`
   * - Cylinder two-site DMRG
     - :func:`~cirten.dmrg` (``two_site=True``, ``max_sweeps=40``, ``tol_energy=1e-11``) with ``max_bond_dim`` :math:`\in \{16, 32, 64\}` for :math:`L_y = 2, 3, 4` (certified :math:`\sigma_E \le 6.74 \times 10^{-7}`)
   * - Runtime environment
     - Wall time ``9.15 s`` on 4 OpenMP threads

.. raw:: html

   </details>

References
----------

- A. Yu. Kitaev, *Fault-tolerant quantum computation by anyons*, Ann. Phys. **303**, 2 (2003).
- A. Kitaev and J. Preskill, *Topological entanglement entropy*, Phys. Rev. Lett. **96**, 110404 (2006).
- M. Levin and X.-G. Wen, *Detecting topological order in a ground state wave function*, Phys. Rev. Lett. **96**, 110405 (2006).
- Benchmark script: ``benchmarks/bench_4b_toric_surface.py`` (results in ``benchmarks/results/bench_4b_toric_surface.json``).
