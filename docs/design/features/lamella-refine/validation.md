# LamellaRefine adversarial validation

| requirement | adversarial check | gate |
|---|---|---|
| LR-001 | Plant one working/reserve appearance seed, alter the condition/group count, or leave an archive without an atomic seal; require refusal before CUDA. | `research/frontier/lamella_refine/test_protocol.py::test_adversarial_confirmation_overlap_or_unsealed_archive_is_refused` |
| LR-002 | Supply an oracle with AP headroom at or below 0.03744 or improvement in only one topology direction; require a pre-GPU negative verdict. | `research/frontier/lamella_refine/test_protocol.py::test_adversarial_partial_oracle_pass_is_still_falsified` |
| LR-003 | Change one loss weight, seed, decoder-grid value, N1 hash, or epoch-order field at resume; require trajectory refusal rather than a warning. | `research/frontier/lamella_refine/test_protocol.py::test_adversarial_resume_mismatch_is_refused` |
| LR-004 | Omit a Cellpose row, replace the official engine, pass AP while regressing boundary/size/topology, or lose one condition by 0.05; require development rejection. | `research/frontier/lamella_refine/test_protocol.py::test_adversarial_development_partial_pass_is_refused` |
| LR-005 | Crash immediately after ledger transition and attempt a rerun; require the archive to remain spent and unavailable for a second verdict. | `research/frontier/lamella_refine/test_protocol.py::test_adversarial_crash_after_burn_cannot_reopen_confirmation` |
| LR-006 | Clear only one comparator CI or improve AP while worsening exact boundary F, d32, BSD, merges, splits, or one condition; require confirmation rejection. | `research/frontier/lamella_refine/test_protocol.py::test_adversarial_confirmation_partial_pass_is_refused` |
| LR-007 | Attempt to register a failed candidate or relabel generation-2 l2 for BS-3; require registry and data-ownership refusal. | `research/frontier/lamella_refine/test_protocol.py::test_adversarial_failed_candidate_or_l2_reuse_is_refused` |
