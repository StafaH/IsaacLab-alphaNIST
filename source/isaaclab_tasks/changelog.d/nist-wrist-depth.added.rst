* Added an opt-in two-wrist depth Factory task with single-channel normalized images
  and spatial-softmax CNN policies, preserving the full variant task's resets and control.
* Declared Franka depth cameras in the shared camera configuration and reused the visual-policy spatial-softmax operation.
* Composed the depth scene, observations and environment directly in the Franka camera recipe.
