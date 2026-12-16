# Validation: FrothSeg scientific contracts

| requirement | adversarial check | gate |
|---|---|---|
| FC-001 | Plant a COCO source without a grouping field and without calibration metadata; admission is refused with the missing boundary named. | `tests/test_data_sources.py::test_adversarial_real_coco_import_requires_grouping_and_calibration` |
| FC-002 | Plant a scoreable split row without truth and plant reserve geometry in the working matrix; both leakage paths are refused. | `tests/test_dataset_splits.py::test_adversarial_split_validation_rejects_scoreable_sample_without_truth`; `tests/test_dataset_splits.py::test_adversarial_working_matrix_validation_rejects_a_reserve_row` |
| FC-003 | Plant an incomplete or unknown method row; the registry refuses a ladder that is not the completed fifteen-method contract. | `tests/test_method_registry.py::test_adversarial_registry_accepts_only_the_completed_method_ladder` |
| FC-004 | Remove a temporal prediction artifact before publication; the staged showcase is refused and the previous complete tree is preserved. | `tests/test_showcase.py::test_adversarial_temporal_publisher_rejects_missing_prediction_artifact` |
| FC-005 | Return malformed or unsuccessful custom-provider data; bootstrap refuses every invalid provider response. | `tests/test_custom_readiness_provider.py::test_adversarial_malformed_or_unsuccessful_provider_is_refused` |
