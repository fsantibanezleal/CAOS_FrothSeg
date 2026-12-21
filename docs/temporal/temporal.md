# Temporal analysis

The temporal lane separates automatic discovery from identity propagation.
Synthetic sequences retain exact instance IDs, motion, and event logs. Video
models state their initialization protocol explicitly.

Every registered method is run over every canonical sequence: 16 methods, 5
sequences, 8 frames, 80 published method-sequence pairs and 640 prediction
frames. Fifteen methods use framewise inference and common identity association;
SAM 2.1 alone uses native prompted propagation. The publication contains 840
temporal artifacts, and the release gate fails on any missing cell.

- [Tracking and event evaluation](01_tracking-and-events.md): the metrics and
  what each one measures.
- [Every method over every sequence](02_the-full-method-matrix.md): the full
  matrix, the two prediction modes and why they are never ranked together, the
  results, and how the evidence is published.
