# Prospective protocol | UCI HAR 240

Question: how much cross-person accuracy survives participant-local updates and subsequent integer conversion? Primary endpoint is pooled six-class macro-F1, secondary accuracy. Report all seeds, their mean and sample SD, and scores by test person. Overlapping windows are dependent. Seed variation measures training randomness only. No significance or equivalence claims.

Only participant metadata inspected on official test before lock. Keep its nine people sealed for scoring. From the sorted 21 official training IDs take positions 5, 10, 15 and 20 (one-based) for development. No refit. Extract per-window mean, SD, minimum, maximum and mean absolute first difference for each of three axes plus magnitude of total acceleration and gyroscope. Fit shared population mean and SD from training client moments only. All methods receive this transform, so isolation in local-only refers to classifier training.

Use one ReLU layer of width 32 and six softmax outputs. Fixed seeds 17, 43, 89. Shuffle each pass, batch 32 including final partial batch, SGD cross-entropy. Compare learning rates 0.03 and 0.1 at rounds 20, 40, 60. Choose the common pair maximizing mean development macro-F1 across seeds and three methods equally, ties favor fewer rounds then smaller rate. Record every development round. Use identical initial weights per seed. Each round:
- Centralized takes one pass over pooled training data.
- FedAvg starts all training clients from the global weights, takes one pass per client and averages parameters by window count.
- Local-only continues each person's own model for one pass. Score every model on all unseen people and average metrics equally across source models. No target adaptation or prediction ensemble.

Freeze the selected checkpoints and scaler with checksums before scoring. Compare float and strict INT8 TFLite FedAvg exports for every seed using training-only calibration (up to 32 evenly spaced windows per client). Check float outputs against reference and tensor types throughout. Measure bytes and single-thread batch-one warm set/invoke/get median and p95 over 1,000 prepared inputs after 50 warmups. Count full float32 parameter payloads both ways per client per round, excluding transport and preprocessing. No model changes based on test results.
