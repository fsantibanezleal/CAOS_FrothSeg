# ConstraintDistill design

## Mechanism

ParetoRouter showed that a learned truth-free router could raise AP, but its independent metric regressors did not preserve size and topology jointly. ConstraintDistill instead solves a mixed-integer constrained allocation only inside each training fold, then distills those discrete choices into a classifier. The oracle is a training target generator, never an inference dependency.

The inference feature vector is inherited from the audited ParetoRouter feature API. Three deterministic classifiers predict one of the frozen N1, Cellpose-SAM, or MorphAffinity arms. A separate output estimates fine-froth risk from the same observable features. Unanimous fine-risk selects Cellpose-SAM, whose frozen arm supplies the required fine-merge floor; otherwise unanimous arm choice is required. Any uncertainty closes to N1.

## Evidence boundary

The architecture and margins were selected through exploratory analysis on the consumed working matrix. Therefore the authenticated group-out-of-fold mechanism result is feasibility and reproducibility evidence only. It cannot support a comparative claim. A pass is followed by full-working model freezing before two new encrypted surfaces are created. Generation 9 supplies independent development evidence and generation 10 supplies separately custodied confirmation.

## Failure modes

The constraint oracle can be infeasible on a training fold; this terminates the candidate rather than relaxing a clause. The distiller can fail to generalize the oracle allocation; all eight mechanism clauses then remain visible. A fine-risk override can preserve merges while losing AP or d32. Member disagreement can overuse N1. Any of those is a valid negative result and cannot be repaired after reading protected evidence.

