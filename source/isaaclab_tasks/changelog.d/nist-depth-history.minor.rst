Added
^^^^^

* Added an optional Factory depth history encoder with shared frame weights,
  ordered feature fusion, and optional activation checkpointing to reduce training
  memory. Existing single-frame policies were unchanged; history policies require
  new checkpoints and unflattened observation history.
