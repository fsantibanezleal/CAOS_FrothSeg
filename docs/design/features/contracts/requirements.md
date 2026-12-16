# Requirements: FrothSeg scientific contracts

Every requirement is expressed against the repository's implemented data and artifact boundaries.

| ID | Requirement | Gate |
|---|---|---|
| FC-001 | WHEN an external frame set is admitted, THE pipeline SHALL require redistribution status, source grouping, calibration status, and review metadata before it can enter a scoreable lane. | `tests/test_data_sources.py::test_committed_source_registry_is_valid` |
| FC-002 | WHEN train, calibration, test, or reserve matrices are built, THE splitter SHALL keep geometry groups and generation seeds disjoint and SHALL reject rows without scoreable truth. | `tests/test_dataset_splits.py::test_reserve_is_disjoint_from_the_working_matrix_on_ids_groups_and_seeds` |
| FC-003 | THE method registry SHALL contain exactly the implemented C1 through C7, L1 through L7, and N1 ladder with executable evidence for its declared lane. | `tests/test_method_registry.py::test_full_method_ladder_is_explicit_and_valid` |
| FC-004 | THE precomputed showcase SHALL cover every registered method and selected case, and every source, label, preview, analysis, event, and provenance file SHALL match its recorded digest. | `tests/test_showcase.py::test_showcase_labels_previews_and_analysis_match_manifest_hashes` |
| FC-005 | IF a custom readiness provider is absent, malformed, or unsuccessful, THEN bootstrap SHALL refuse it rather than silently substituting the template engine. | `tests/test_custom_readiness_provider.py::test_product_provider_does_not_need_the_template_engine` |
