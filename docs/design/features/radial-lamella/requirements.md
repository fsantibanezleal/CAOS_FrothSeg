# RadialLamella negative-result contract

| ID | Requirement | Gate |
|---|---|---|
| RL-001 | RadialLamella SHALL retain the registered radial target, polygon decoder, and output-shape implementation as a sibling of LamellaStar rather than silently changing BS-1. | `research/frontier/radial_lamella/test_radial.py::test_radial_model_preserves_lamellastar_shape_and_emits_requested_rays`, `research/frontier/radial_lamella/test_radial.py::test_oracle_radial_target_decodes_two_nonoverlapping_instances` |
| RL-002 | The completed study SHALL retain all three fixed 120-epoch GPU members, their checkpoint hashes, and the hash of the preregistration that governed them. | `research/frontier/radial_lamella/test_development_result.py::test_completed_gpu_campaign_is_hash_bound_and_three_seeded` |
| RL-003 | A failed development admission SHALL remain a negative result and SHALL NOT open or imply evidence from test, confirmation, or either reserve generation. | `research/frontier/radial_lamella/test_development_result.py::test_development_null_keeps_every_protected_surface_closed` |
| RL-004 | Product and research consumers SHALL treat the compact result as non-admitted evidence and SHALL preserve the external full-report receipt without promoting large training artifacts into the repository. | `research/frontier/radial_lamella/test_development_result.py::test_adversarial_result_cannot_be_interpreted_as_admitted`, `research/frontier/radial_lamella/test_development_result.py::test_adversarial_compact_record_preserves_external_receipt` |
