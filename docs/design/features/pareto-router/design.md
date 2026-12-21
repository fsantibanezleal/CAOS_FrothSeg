# ParetoRouter design

## Why a router is the next mechanism

MorphAffinity's best fixed configuration improved AP and boundary evidence while preserving Cellpose-SAM's zero coarse-split mean, but it damaged d32, distribution distance, fine-froth merges, and one N1 condition floor. A truth-guided mixed-integer feasibility calculation over the frozen N1, Cellpose-SAM, and MorphAffinity rows found a 33/15/16 arm partition that satisfies every calibration clause at mean AP 0.603125. That calculation is an upper bound, not candidate evidence. It establishes that the frozen arm set contains a passing partition and that the missing mechanism is case routing rather than another segmentation decoder.

## Truth-free inference contract

The router sees only normalized image statistics and information computed from the three predictions: instance count, foreground fraction, predicted diameter summaries, boundary support, pairwise count and d32 disagreement, foreground IoU, and boundary IoU. Ground truth is used only to create training targets on working data. Identity, condition, seeds, generator specification, and protected metadata are structurally absent from the inference API.

The model predicts AP, exact-boundary F, d32 error, BSD distance, merges, and splits for each arm. Three deterministic width-64 PyTorch members use the preregistered utility to choose one arm. The decision is accepted only when all three members agree. Any uncertainty or required-arm failure closes to N1 and remains in the shared finite failure accounting.

## Group-cross-fitted mechanism gate

All 320 train, validation, and calibration cases are mechanism-design data. Group IDs assign five deterministic folds but never enter features. Each decision is produced by models trained without that case's group. The terminal report retains all arm rows, selected rows, member predictions, decisions, fold assignments, code hashes, and working-cache identity, then recomputes its own verdict before sealing.

This is not independent evidence. A pass permits design of a separately reviewed protected protocol only. A failure stops N8. N7's encrypted generations remain unopened in either case.

## Protected boundary

A later N8 evidence protocol must freeze the final router and its training receipt before creating fresh generation-9 and generation-10 surfaces. Those surfaces require independent cryptographic plans, distinct owner-held identities, authenticated one-use access, and the same comparator, morphometry, topology, condition, and paired-interval clauses used by the prior frontier programme. Even a complete synthetic confirmation would not establish plant accuracy without accepted real froth evidence.

## Executed result

The terminal group-cross-fitted mechanism gate retained all 320 working cases and trained fifteen out-of-fold members. ParetoRouter selected N1 for 132 cases, Cellpose-SAM for 61, and MorphAffinity for 127. It reached mean AP 0.670121875 versus N1 at 0.575215625 and Cellpose-SAM at 0.5099625, with exact-boundary F 0.770953125 and BSD distance 0.42018125. It failed three mandatory preservation clauses: d32 error was 0.0335796875 against the better comparator's 0.0298221875, fine-froth merges were 50.25 against 49.35, and coarse-froth splits were 0.5 against the native comparator floor of 0.3. The mechanism result is a terminal null. No protected surface was created, and no test or reserve data was read. Compact evidence is retained in `research/frontier/pareto_router/MECHANISM_RESULT.json`.
