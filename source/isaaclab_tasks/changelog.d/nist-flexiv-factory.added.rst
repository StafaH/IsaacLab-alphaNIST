* Registered ``IsaacContrib-Factory-Variant-Flexiv`` using the shared Factory variant MDP, GN01 grasp geometry and robot-specific action presets, with nominal training actuators separate from SRL replay.
* Corrected the packaged Flexiv arm's collision API placement so Newton imports its existing colliders.
* Fit GN01 reset openings to the part geometry and linked joint limits, and skip collisionless tool frames during full-robot reset validation.
* Convert reset collision search radii to mesh units so the millimetre-authored GN01 colliders reject penetrating states.
