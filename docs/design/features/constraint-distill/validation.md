# ConstraintDistill adversarial validation

| Requirement | Adversarial check | Gate |
|---|---|---|
| CD-001 | Attempt to pass truth to the inference decision and require a signature failure. | `research/frontier/constraint_distill/test_distiller.py::test_adversarial_inference_never_accepts_truth_or_metadata_and_fails_closed` |
| CD-002 | Remove an arm or supply incomplete training evidence and require refusal. | `research/frontier/constraint_distill/test_distiller.py::test_adversarial_constraint_oracle_uses_only_training_indices_and_satisfies_fixed_margins` |
| CD-003 | Change a frozen margin, architecture value, or retained report configuration and require refusal. | `research/frontier/constraint_distill/test_distiller.py::test_adversarial_frozen_configuration_rejects_post_result_tuning`, `research/frontier/constraint_distill/test_mechanism.py::test_adversarial_config_and_candidate_row_forgery_are_refused` |
| CD-004 | Force disagreement, malformed output, invalid features, and fine-risk unanimity; require the exact fail-close or override. | `research/frontier/constraint_distill/test_distiller.py::test_adversarial_inference_never_accepts_truth_or_metadata_and_fails_closed` |
| CD-005 | Substitute a candidate row while recomputing summaries and clauses; require retained-decision verification to detect it. | `research/frontier/constraint_distill/test_mechanism.py::test_adversarial_config_and_candidate_row_forgery_are_refused` |
| CD-006 | Seal a null and request protected design; require refusal. Seal a consistent pass and authorize only the later protocol. | `research/frontier/constraint_distill/test_mechanism.py::test_adversarial_authenticated_null_refuses_protected_design_and_tampering`, `research/frontier/constraint_distill/test_mechanism.py::test_adversarial_only_complete_authenticated_pass_authorizes_protected_design` |
| CD-007 | Supply malformed output dimensions or an invalid feature row; require complete case retention and explicit N1 fail-close. | `research/frontier/constraint_distill/test_protected_model.py::test_adversarial_protected_selection_retains_every_case_and_fails_closed` |
| CD-008 | Force cross-surface overlap, equal recipients, or public seed disclosure; require refusal. | `research/frontier/constraint_distill/test_protocol.py::test_adversarial_plans_are_fresh_complete_and_cross_disjoint`, `research/frontier/constraint_distill/test_protocol.py::test_adversarial_surfaces_are_encrypted_distinct_and_hide_private_plan` |
| CD-009 | Burn and open development, then attempt a second access; require permanent refusal. | `research/frontier/constraint_distill/test_protocol.py::test_adversarial_burn_precedes_access_and_surface_cannot_reopen` |

