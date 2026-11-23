* Added an opt-in two-wrist depth Factory task with single-channel normalized images
  and spatial-softmax CNN policies, preserving the full variant task's resets and control.
* Declared Franka depth cameras in the shared camera configuration and kept spatial-softmax pooling in the owning policy modules.
* Composed the depth scene, observations and environment directly in the Franka camera recipe.
* Kept depth processing, models and runner configurations alongside the existing visual implementations.
