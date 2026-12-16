# Validation: FrothSeg companion website

| requirement | adversarial check | gate |
|---|---|---|
| WS-001 | Remove the executive data file; the SDD gate names the missing boundary and refuses the product before publication. | `tests/test_spec_guards.py::test_adversarial_view_missing_file_fails_naming_it_and_the_guide` |
| WS-002 | Omit a declared story route from the runner; the gate refuses a story whose measured routes differ from product.json. local-only: this browser-script adversary requires the pinned Node runtime. | `tests/adversarial/test_fix_round_0_09_0.py::test_the_runner_refuses_a_route_list_that_omits_declared_story_routes` |
| WS-003 | Supply nested Pages mounts and direct story paths; the browser harness proves the configured base and refuses a wrong origin. | `tests/browser/story_preview_base.py::test_adversarial_pages_subpaths_and_nested_mounts` |
| WS-004 | Supply a noncanonical Pages origin or mismatched CNAME; live validation refuses it before network acceptance. | `tests/adversarial/test_check_live_domain.py::test_live_check_refuses_noncanonical_pages_origins` |
| WS-005 | Remove the mandatory workbench focus measurement; the gate runner rejects the weakened viewport journey. local-only: this browser-script adversary requires the pinned Node runtime. | `tests/adversarial/test_fix_round_0_09_0.py::test_the_runner_refuses_arguments_that_make_the_focus_check_measure_nothing` |
