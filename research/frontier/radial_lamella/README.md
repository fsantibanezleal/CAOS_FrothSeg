# RadialLamella (N2 research candidate)

This directory contains the fixed protocol, implementation, and compact development result for the FrothSeg RadialLamella research candidate. It is deliberately separate from the accepted N1 implementation.

The protocol forbids reading the consumed test surfaces for selection and forbids opening generation-2 reserve slice `l2` unless the fixed development gate passes. `experiment.py` is the executable training/evaluation driver; outputs default to `$CAOS_TRAINING_ROOT/frothseg-radial-lamella`.

The three-seed CUDA study completed on 2026-12-16. Development mean AP was `0.07490625` against the reproduced N1 validation AP of `0.524`. The merge and split direction clauses passed, but the AP-margin and no-large-condition-regression clauses failed. The registered verdict is therefore `null-development`; no test or reserve surface was opened and no confirmation bootstrap was performed.

`DEVELOPMENT_RESULT.json` is the compact, checksum-bound record. Large checkpoints and the full per-case report remain under `$CAOS_TRAINING_ROOT/frothseg-radial-lamella`; the default training root is `E:/_Training/CAOS_FrothSeg`.
