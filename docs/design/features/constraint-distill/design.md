# ConstraintDistill design

## Mechanism

ParetoRouter showed that a learned truth-free router could raise AP, but its independent metric regressors did not preserve size and topology jointly. ConstraintDistill instead solves a mixed-integer constrained allocation only inside each training fold, then distills those discrete choices into a classifier. The oracle is a training target generator, never an inference dependency.

The inference feature vector is inherited from the audited ParetoRouter feature API. Three deterministic classifiers predict one of the frozen N1, Cellpose-SAM, or MorphAffinity arms. A separate output estimates fine-froth risk from the same observable features. Unanimous fine-risk selects Cellpose-SAM, whose frozen arm supplies the required fine-merge floor; otherwise unanimous arm choice is required. Any uncertainty closes to N1.

## Evidence boundary

The architecture and margins were selected through exploratory analysis on the consumed working matrix. Therefore the authenticated group-out-of-fold mechanism result is feasibility and reproducibility evidence only. It cannot support a comparative claim. A pass is followed by full-working model freezing before two new encrypted surfaces are created. Generation 9 supplies independent development evidence and generation 10 supplies separately custodied confirmation.

## Failure modes

The constraint oracle can be infeasible on a training fold; this terminates the candidate rather than relaxing a clause. The distiller can fail to generalize the oracle allocation; all eight mechanism clauses then remain visible. A fine-risk override can preserve merges while losing AP or d32. Member disagreement can overuse N1. Any of those is a valid negative result and cannot be repaired after reading protected evidence.

## Executed mechanism result

The first authenticated execution retained all 320 cases and passed every working-mechanism clause. ConstraintDistill selected N1 for 159 cases, Cellpose-SAM for 81, and MorphAffinity for 80. Mean AP was 0.650009375, exact-boundary F was 0.7421546875, d32 relative error was 0.0279596875, BSD distance was 0.43609375, fine-froth merges were 49.35, and coarse-froth splits were 0.3. This result is exploratory because the design was selected on the same working matrix. It authorizes protected-protocol implementation only; it is not a superiority result and does not promote the method to the product registry or website.

## Independent development result

Generation 11 was permanently spent and opened once after the corrected CPU-only custody verification passed. ConstraintDistill reached AP 0.59634375 against N1 at 0.521578125 and Cellpose-SAM at 0.5086796875. The paired 95 percent lower bounds were 0.0692419921875 and 0.0822890625. All boundary, d32, BSD, fine-merge, coarse-split, condition-retention, and condition-floor clauses passed. Generation 12 remains sealed-unspent; the development result is not yet confirmation and does not authorize registry or web promotion by itself.

## Independent confirmation result

Generation 12 was permanently spent and opened once only after development passed. ConstraintDistill reached AP 0.604515625 against N1 at 0.5291171875 and Cellpose-SAM at 0.51358984375. The paired 95 percent lower bounds were 0.06958203125 against N1 and 0.08465615234375 against Cellpose-SAM, above the registered zero and 0.011828125 thresholds. All boundary, d32, BSD, fine-merge, coarse-split, condition-retention, and condition-floor clauses passed. This confirms the proposal on two independent synthetic generations. It does not establish plant accuracy because accepted real froth evidence remains absent.

