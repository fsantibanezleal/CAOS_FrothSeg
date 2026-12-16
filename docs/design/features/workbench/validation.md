# Validation: FrothSeg evidence workbench

| requirement | adversarial check | gate |
|---|---|---|
| FW-001 | Remove a method-case artifact from a staged publication; publication is refused before the complete showcase tree is replaced. | `tests/test_showcase.py::test_adversarial_temporal_publisher_rejects_missing_prediction_artifact` |
| FW-002 | Remove a temporal prediction while keeping its manifest row; the temporal publisher names and refuses the missing evidence. | `tests/test_showcase.py::test_adversarial_temporal_publisher_rejects_missing_prediction_artifact` |
| FW-003 | Pass gate arguments that would omit the required focus and live controls; the runner refuses the weakened measurement. local-only: this browser-script adversary requires the pinned Node runtime. | `tests/adversarial/test_fix_round_0_09_0.py::test_the_runner_refuses_arguments_that_make_the_focus_check_measure_nothing` |
| FW-004 | Declare story routes and then omit one from the measured route list; the gate runner refuses the incomplete control journey. local-only: this browser-script adversary requires the pinned Node runtime. | `tests/adversarial/test_fix_round_0_09_0.py::test_the_runner_refuses_a_route_list_that_omits_declared_story_routes` |
| FW-005 | Change the application kind or waive focus on a workbench; the SDD and gate runner refuse the invalid product shape. | `tests/adversarial/test_app_kind.py::test_a_waiver_on_a_workbench_fails` |
