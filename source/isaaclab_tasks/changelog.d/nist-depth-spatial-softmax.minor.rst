Added
^^^^^

* Added spatial softmax as an optional pooling method for the Factory depth student
  encoder. Average pooling remains the default; select spatial softmax with
  ``agent.student.encoder_cfg.<camera>.pooling=spatial_softmax``.
