# Test Coverage Tracker (`cirten`)

Human-maintained symbol-level coverage tracker following `CONTRIBUTING.md` §4. Every public and private mathematical symbol in `cirten/` is listed with its verification oracle pattern.

## Oracle Pattern Codes

| Code | Name | Meaning |
|---|---|---|
| **A** | Round-trip | Function pair is mutual inverse (e.g. `from_statevector` / `to_statevector`, HDF5 save/load) |
| **B** | Reference | Closed-form analytical value from exact formula |
| **C** | Identity | Algebraic invariant (orthogonality, Hermiticity, Ritz residual, sum rule) |
| **D** | Property | Shapes, bounds, monotonicity, error checks, roundoff floor |
| **E** | Oracle | Independent dense-matrix / ED / `scipy.linalg.expm` calculation |
| **F** | Cross-backend | Two independent algorithms/backends agree |
| **G** | Smoke | End-to-end invariant check |

## Module Summary

| Module | Tier | Status | Test File | Notes |
|---|---|---|---|---|
| Architecture & Contract | T0 | Complete | `tests/test_architecture.py` | Import DAG, backend/interop isolation, `__all__`, API budget, docstring math, LOC cap |
| `cirten._ops` | T0 | Complete | `tests/test_ops.py` | Contractions, QR/LQ/SVD, Householder (`dormqr`/`zunmqr`), Krylov, entropy, `H^H H` |
| `cirten._io` | T1 | Complete | `tests/test_mps.py`, `tests/test_mpo.py` | Atomic versioned HDF5 save/load for MPS/MPO + site metadata/operators |
| `cirten._mpo_build` | T0 | Complete | `tests/test_mpo.py` | Sequential-SVD bilinear factorization, roundoff floor, MPO compression, assembly |
| `cirten.results` | T0 | Complete | `tests/test_site.py`, `tests/test_ed.py` | `StateResult`, `SpectrumResult`, `TDVPResult`, `SpectralResult` |
| `cirten.site` | T0 | Complete | `tests/test_site.py` | `Site`, `Site.spin`, `Site.boson`, charge/leg metadata |
| `cirten.ordering` | T0 | Complete | `tests/test_ordering.py` | `order_sites` (RCM, spectral, snake, identity) & `_ordering_cost` |
| `cirten.mps` | T1 | Complete | `tests/test_mps.py` | Canonical `MPS`, Schmidt spectra, `compress`, `add`, `astype`, HDF5 |
| `cirten.mpo` | T1 | Complete | `tests/test_mpo.py` | `MPO`, `MPOBuilder`, non-Hermitian `dagger`, `variance`, `apply`, `is_hermitian` |
| `cirten.ed` | T0 | Complete | `tests/test_ed.py` | Matrix-free `exact_diag` + truncation certificates |
| `cirten._krylov` | T0 | Complete | `tests/test_excitations.py` | Full-reorth Lanczos & deflated multi-round Block Lanczos with exact Ritz residuals |
| `cirten.backends` | T2 | Complete | `tests/test_backends.py` | `SolverBackend` protocol, mock backend, `TenPyBackend`, native sparse 1-site TDVP (`_tdvp_native`) |
| `cirten._dmrg_x` | T2 | Complete | `tests/test_dmrg.py` | Unified 2-site MTMPS engine (MTDMRG, DMRG-X, MTDMRG-X, Krylov-X) |
| `cirten.dmrg` | T2 | Complete | `tests/test_dmrg.py` | 1-site 3S, 2-site, orthogonalized, MTDMRG, DMRG-X, MTDMRG-X |
| `cirten.excitations` | T2 | Complete | `tests/test_excitations.py` | Real/complex QEA, Householder QR, Block Lanczos, Ritz residuals |
| `cirten.tdvp` | T2 | Complete | `tests/test_tdvp.py` | 2-site/1-site TDVP & `spectral_function` |
| `cirten.analysis` | T0 | Complete | `tests/test_analysis.py` | Observables, entanglement, transitions, IPR, Hungarian, Walsh-Hadamard |
| `cirten.interop` | T2 | Complete | `tests/test_interop.py` | `scqubits`, `qutip`, `dynamiqs`, `ModelBackend` |

## Core IR & Exact Oracle Coverage

| Module | Symbol | Pattern | Test(s) |
|---|---|---|---|
| `cirten._ops` | `promote_dtype`, `is_complex_dtype` | D | `test_dtype_helpers` |
| `cirten._ops` | `qr_left`, `lq_right` | A, C | `test_qr_left_and_lq_right_identities` |
| `cirten._ops` | `svd_truncate` | A, C, D | `test_svd_truncate_exact_error_svd_min_and_rank_zero` |
| `cirten._ops` | `HouseholderNullspaceQR`, `build_householder_nullspace` | C, D | `test_householder_nullspace_qr_orthogonality_and_edges` |
| `cirten._ops` | `step_left_env`, `step_right_env`, `apply_eff_1site`, `apply_eff_2site`, `diag_eff_2site` | E | `test_env_steps_and_effective_hamiltonians_vs_dense`, `test_diag_eff_2site_matches_explicit_columns` |
| `cirten._ops` | `krylov_solve`, `_sort_eigenvalues` | B, E, F | `test_krylov_solve_hermitian_which_consistency`, `test_krylov_solve_non_hermitian` |
| `cirten._ops` | `renyi_entropy`, `estimate_dmrg_memory_bytes` | B, D | `test_entropy_memory_and_multibond_mpo_apply` |
| `cirten._ops` | `apply_mpo_to_statevector`, `mpo_norm_sq_expectation` | E | `test_entropy_memory_and_multibond_mpo_apply` |
| `cirten._ops` | `shift_right_step`, `shift_left_step`, `canonical_sweep_*`, `compute_canonical_forms` | A, C, E | `test_mps_statevector_roundtrip_canonical_and_schmidt_oracle`, `test_mps_unnormalized_move_center_add_and_single_site` |
| `cirten.site` | `Site`, `Site.spin`, `Site.boson`, `Site.op`, `Site.with_operators`, `_validate_*` | C, D | `test_site_spin_half_and_spin_one_commutators`, `test_site_boson_commutator_and_quadratures`, `test_site_metadata_and_validation` |
| `cirten.results` | `StateResult`, `SpectrumResult` | B, D | `test_state_result_high_energy_error_bound`, `test_exact_diag_truncation_certificate_and_edge_cases` |
| `cirten.ordering` | `order_sites`, `_ordering_cost`, `_spectral_order_component`, `_snake_order` | B, D | `test_order_sites_valid_permutation_and_bandwidth_reduction`, `test_snake_order_2d_grid_and_disconnected_spectral` |
| `cirten._io` | `save_mps_h5`, `load_mps_h5`, `save_mpo_h5`, `load_mpo_h5`, `write_sites_metadata`, `read_sites_metadata` | A, D | `test_mps_hdf5_roundtrip_operators_and_kind_guard`, `test_mpo_non_hermitian_unnormalized_hdf5_and_validation` |
| `cirten._mpo_build` | `factorize_upper_bilinear`, `reconstruct_upper_bilinear`, `compress_mpo_tensors`, `assemble_dense_mpo`, `validate_mpo_tensors` | A, D, E | `test_bilinear_factorization_roundtrip_and_roundoff_floor`, `test_mpo_builder_dense_oracle_bilinear_strings_cells_and_compress` |
| `cirten.mps` | `MPS` (`canonicalize`, `move_center`, `compress`, `overlap`, `add`, `astype`, `from_product`, `from_statevector`, `save`, `load`, `singular_values`, `all_singular_values`, `canonical_forms`) | A, C, D, E | `tests/test_mps.py` |
| `cirten.mpo` | `MPO`, `MPOBuilder` (`add_local`, `add_local_energies`, `add_bilinear`, `add_string`, `add_cell_mpo`, `build`, `dagger`, `is_hermitian`, `expectation`, `variance`, `apply`, `compress`, `save`, `load`) | A, C, D, E | `tests/test_mpo.py` |
| `cirten.ed` | `exact_diag`, `_bond_entropies` | B, D, E | `tests/test_ed.py` |

## Solvers & Backends Coverage

| Module | Symbol | Pattern | Test(s) |
|---|---|---|---|
| `cirten._krylov` | `_coerce_vector`, `lanczos_spectral`, `block_lanczos`, `_score_block_round`, `_reorth_next_block`, `svd_orthonormalize_cols`, `match_targets_hungarian`, `_jd_correction_step`, `_refined_gram_evecs`, `_select_refined_single`, `_select_refined_block`, `block_davidson_x`, `select_block_lanczos_indices` | C, D, E | `test_krylov_and_block_lanczos_exact_ritz_residuals`, `test_dmrg_x_interior_eigenstate_l5_matches_ed`, `test_block_davidson_x_projected_jd_interior_oracle`, `test_block_davidson_x_multitarget_interior_cluster_oracle`, `test_qea_l1_and_error_guards` |
| `cirten.backends.base` | `SolverBackend` | D, F | `test_solver_backend_protocol_and_mock_dispatch` |
| `cirten.backends` | `get_backend`, `TenPyBackend`, `to_tenpy_mpo`, `to_tenpy_mps`, `from_tenpy_mps` (canonical fast-path), `_is_triangular_automaton_mpo`, `_make_tenpy_sites`, `_apply_shift_to_mpo_tensors`, `_solve_projected_dense`, `_solve_single_site_exact`, `_solve_two_site_exact`, `_evolve_single_site_exact` | A, D, E, F | `tests/test_backends.py`, `test_dmrg_l2_all_paths_match_ed`, `test_dmrg_l1_and_validation_guards`, `test_tdvp_matches_exact_expm_l1_l2_l3_shift_offset_and_unnormalized` |
| `cirten.backends._tdvp_native` | `evolve_native_1site_tdvp`, `_compile_mpo`, `_step_left_iso`, `_step_right_iso`, `_make_apply_1site`, `_make_apply_0site`, `_lanczos_expm`, `_tdvp1_symmetric_step` | A, B, E, F | `test_native_1site_tdvp_matches_tenpy_and_expm_with_nonunit_norm_and_shift`, `tests/test_tdvp.py` |
| `cirten._dmrg_x` | `run_mtmps_dmrg`, `_orthonormalize_center_states`, `_init_mtmps_from_states`, `_step_overlap_left`, `_step_overlap_right`, `_project_target_2site`, `_select_local_target_states`, `_solve_local_lowest`, `_extract_and_polish_mtmps`, `_mtmps_half_sweep_right`, `_mtmps_half_sweep_left`, `_update_2site_bond`, `_default_mtmps_seeds`, `_solve_mtmps_l1` | C, D, E, F | `tests/test_dmrg.py` |
| `cirten.dmrg` | `dmrg`, `_validate_state_matches_mpo`, `_build_state_result`, `_is_single_product_config`, `_normalize_target_list`, `_make_excited_seed`, `_package_spectrum`, `_validate_mtmps_unused_kwargs` | B, C, D, E, F | `tests/test_dmrg.py` |
| `cirten.excitations` | `TangentSpace` (`hamiltonian`, `dim`, `dtype`, `ground_energy_shifted`, `ground_energy`, `unpack_site_tensors`, `pack_site_gradients`, `matvec`, `to_mps`, `project_linear_operator`, `krylov_spectral`, `block_lanczos`, `solve`, `_package_tangent_vectors`), `tangent_excitations` (uses `_ops.tangent_linear_op_grads`) | C, D, E, F | `tests/test_excitations.py` |
| `cirten.tdvp` | `tdvp`, `spectral_function`, `_uniform_dt`, `_validate_spectral_inputs`, `_chunked_fourier_transform`, `_spectral_window` | B, C, D, E, F | `tests/test_tdvp.py` |

## Analysis & Interop Coverage

| Module | Symbol | Pattern | Test(s) |
|---|---|---|---|
| `cirten._analysis_core` | `check_int_index`, `product_overlap_sq`, `normalize_config_batch`, `sample_mps_ipr`, `fwht_pauli_weights` | A, B, C, D, E, F | `tests/test_analysis.py` |
| `cirten.analysis` | `expectation`, `correlator`, `entanglement_entropy`, `transition_elements`, `bare_overlaps`, `match_bare_states`, `effective_pauli_hamiltonian`, `_unwrap_mps`, `_resolve_site_ops`, `_contract_single_site_exp`, `_init_left_transfer`, `_step_left_transfer`, `_close_right_transfer`, `_correlator_ordered_pair` | A, B, C, D, E, F | `tests/test_analysis.py` |
| `cirten.interop.scqubits` | `from_scqubits`, `_to_dense_array`, `_eval_scq_operator`, `_has_zero_required_args`, `_site_from_subsystem`, `_merge_term_factors`, `_combine_binop_monomials`, `_parse_expr_to_monomials`, `_eval_single_site_or_euler_call`, `_add_dense_fallback_term`, `_add_scqubits_interaction` | C, D, E, F | `test_interop_imports_are_strictly_lazy`, `test_from_scqubits_hilbertspace_circuit_and_dmrg_orth_regression` |
| `cirten.interop.qutip` | `to_qutip`, `from_qutip`, `_import_qutip`, `_qobj_to_ndarray` (uses `_mpo_build.dense_operator_to_mpo_tensors`) | A, D, E | `test_qutip_roundtrip_dense_sparse_and_error_guards` |
| `cirten.interop.dynamiqs` | `to_dynamiqs` (live NumPy projection oracle + mocked `asqarray` wrapper) | D, E | `test_to_dynamiqs_manifold_projection_validation_and_wrapper` |
| `cirten.interop.model_backend` | `CirtenModelBackend`, `as_model_backend` | D, E, F | `test_as_model_backend_bias_sweep_default_dmrg_and_guards` |

## Changelog

- 2026-12-16: Core architecture gates (`tests/test_architecture.py`), canonical dense IR (`Site`, `MPS`, `MPO`, `MPOBuilder`), HDF5 persistence, site ordering, and matrix-free `exact_diag` completed (43 unit tests).
- 2026-12-16: Solvers and backends (`TenPyBackend`, unified `dmrg`, `TangentSpace` QEA, `tdvp`, `spectral_function`) completed (83 tests passing).
- 2026-12-16: Analysis diagnostics and lazy simulator interop (`scqubits`, QuTiP 5, `dynamiqs`, `ModelBackend`) completed, including sparse QuTiP 5 `full()`, unambiguous bare-config parsing, and orthogonalized DMRG `orthogonal_to` / `e_shift_orth` retry (99 tests passing).
- 2026-12-16: Benchmark-driven upgrades: entangled random `_default_mtmps_seeds` (4-body stabilizer escape), preconditioned Projected Jacobi-Davidson + Refined Ritz (`diag_eff_2site`, `_jd_correction_step`, `_select_refined_single`), and cluster-aware multi-target Refined Ritz block extraction (`_refined_gram_evecs`, `_select_refined_block`), verified by 104 unit/integration tests, 10/10 public standalone literature/many-body/QEC benchmarks, and Sphinx v0.1.0 documentation (`sphinx-build -W` clean).
- 2026-12-17: TDVP backend upgrades & full capability benchmark coverage: canonical fast-path `from_tenpy_mps` (84x faster per-step conversion) and pure-NumPy identity-/sparsity-aware 1-site projector-splitting TDVP engine (`cirten.backends._tdvp_native`, ~3x faster than pure-Python `np_conserved` while matching TeNPy `SingleSiteTDVPEngine` and exact `expm`, locked by `test_native_1site_tdvp_matches_tenpy_and_expm_with_nonunit_norm_and_shift`), plus literature/analytical benchmarks closing `transition_elements`, `correlator`, `spectral_function`, and `tdvp` (105 unit/integration tests, 11/11 standalone benchmarks).
