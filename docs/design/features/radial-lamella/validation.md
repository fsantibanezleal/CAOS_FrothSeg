# RadialLamella adversarial validation

| requirement | adversarial check | gate |
|---|---|---|
| RL-001 | Request a ray count outside the architecture contract or decode an exact two-instance oracle; require refusal or two distinct instances rather than a plausible malformed output. | `research/frontier/radial_lamella/test_radial.py::test_adversarial_invalid_ray_count_is_refused`, `research/frontier/radial_lamella/test_radial.py::test_adversarial_exact_oracle_keeps_instances_distinct` |
| RL-002 | Change the protocol bytes, member seeds, epoch count, or checkpoint-hash inventory; require the evidence binding to fail. | `research/frontier/radial_lamella/test_development_result.py::test_adversarial_compact_record_preserves_external_receipt` |
| RL-003 | Attempt to reinterpret the negative AP delta or partially passing topology counts as admission; require the failed clauses and context-only comparator values to remain explicit. | `research/frontier/radial_lamella/test_development_result.py::test_adversarial_result_cannot_be_interpreted_as_admitted` |
| RL-004 | Remove or redirect the external receipt; require the compact record to retain an external training-root path, byte count, and digest rather than an unbound claim. | `research/frontier/radial_lamella/test_development_result.py::test_adversarial_compact_record_preserves_external_receipt` |
