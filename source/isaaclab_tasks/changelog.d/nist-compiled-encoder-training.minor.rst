Added
^^^^^

* Added configurable checkpointed training chunks and CUDA compilation to the Factory point-set and symmetry-pose encoders,
  preserving eager inference, export, and checkpoint weight keys.

Changed
^^^^^^^

* Enabled FP32 compiled encoder training in ``FactorySymmetryPPORunnerCfg``, with point-cloud chunks of 512 observations and
  pose chunks of 2048 observations for both actor and critic. To retain eager training, set ``compile_training=False`` on
  each encoder; also set ``training_chunk_size=None`` to restore unchunked execution.
