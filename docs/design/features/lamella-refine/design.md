# LamellaRefine design

## Hypothesis and adverse evidence

BS-3 asks whether image-conditioned residual detail can correct exact lamella placement while retaining N1's dense foreground, boundary, distance, and centre representation. N1's two-pixel boundary F is already about 0.9876, while exact-pixel F is about 0.6169. That leaves a possible seam-localization gap, but not proof of topological headroom. Boundary Adaptation (arXiv `2612.00311`) warns that topology-preserving sparse refinement cannot recover missing components or holes. The preregistered truth-guided oracle is therefore a hard falsification gate, not a favorable diagnostic selected after training.

## Components and order

1. Freeze the preregistration and source/dataset/checkpoint hashes.
2. Generate the fixed generation-3 archive without visual or numerical inspection; prove four-key overlap isolation and atomically seal it.
3. Run the calibration-only CPU oracle. A failed mechanism ends BS-3 before CUDA.
4. Exercise CUDA forward, loss, backward, checkpoint, resume, and decode.
5. Train the first fixed member. Its kill rules decide whether members two and three are permitted.
6. Freeze calibration once and score candidate, N1, and official Cellpose-SAM on development.
7. Only a full development pass authorizes atomic confirmation-ledger burn and one common evaluation.

## Model-release slot

The planned research slot is governed by the existing `model-release` envelope but remains external and research-only until confirmation admission. Its compact document must bind candidate id and version, frozen N1 member hashes, source dataset hash, architecture/loss/seed/optimizer configuration, selected checkpoint hashes, resume history digest, calibration, official Cellpose run hash, confirmation seal/ledger hash, metric implementation, and verdict. Missing or mismatched fields refuse inference or promotion; no large field cache or checkpoint is committed merely to make the slot appear complete.

## Evaluator contract

All arms receive identical image bytes and truth. N1 and BS-3 use their frozen watershed decoders; Cellpose-SAM uses its immutable official instance decoder. Every result then enters the same `full_instance_metrics`, failure-row, group-aggregation, condition-aggregation, topology, boundary, BSD, and d32 pipeline. A native decoder difference is not hidden as a common decoder; the common contract begins at instance labels and explicitly records each frozen decoder. N3 never opens the published mixed learned-v2 NPZ because it also contains consumed-test arrays. It filters the frozen generator matrix by metadata before rendering and seals a separate 192-train, 64-validation, 64-calibration working archive; producer, contract, case-identity, and archive hashes bind the frozen fields, every recovery bundle, calibration evidence, and candidate identity.

The shared failure-row constructor is part of that contract, not error handling left to an adapter. It assigns the exact finite penalties fixed in the preregistration, retains the case in every denominator, and records the failure class. The confirmation NPZ exists only in memory before it is encrypted to a bound age public recipient; the private identity is held outside the study output. Archive access requires the atomic burn's one-use capability and external identity, permanently claims an fsynced access receipt before in-memory decryption, and refuses every later open. Canonical comparator run, declared weight/checkpoint, embedded decoder/calibration, and inference-setting hashes are sealed and checked again before the atomic burn. Seal and burn use unique sibling files with write, flush, fsync, and `os.replace`, and burn uses an exclusive interprocess claim, so an injected crash leaves one complete prior or next state.

## Failure and ownership

Official Cellpose unavailability blocks comparison. A pre-seal overlap, encryption, recipient, or hash mismatch stops without CUDA. A crash after atomic confirmation burn or access claim consumes generation 3. Generation-2 l2 remains BS-2-owned and cannot be recycled. Any failed gate is a retained negative result and never an accepted model.
