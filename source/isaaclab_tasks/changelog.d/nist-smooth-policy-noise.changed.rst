* Replaced hard-clipped state-dependent Gaussian exploration in the shared NIST state,
  depth, and shared-decoder defaults with an arctangent mapping in log-std space.
  Preserved configured bounds and initial std while retaining gradients beyond the
  former cutoffs. New std-head weights have a different interpretation: start fresh
  training, and retain the saved distribution class when replaying old checkpoints.
* Added separate state/visual reset-bank arm and gripper std heatmaps, mean curves,
  and measurement coverage under ``Policy/`` for finite-success PPO. Measured actual episode starts
  without extra rendering; displayed the latest observation of each bank slot on the
  logging rank, weighted slots equally, and left unobserved cells blank.
