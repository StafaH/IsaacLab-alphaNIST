* Keep variant reset states with their source physical randomization, reject unstable physics replays,
  verify restored grasps, and open pickup candidates for wider resting faces.
* Collected camera pickup poses on their fixed board support instead of restoring the board over table-level poses.
* Kept resting-pose samples in their source physical domain and verified that pickup starts remain stationary.
* Limited grasp-validation commands to selected candidates; inactive worlds keep open jaws.
* Removed the duplicated BNC bayonet turn so its reset path remains continuous at the segment boundary.
* Built reset alignment equivalents with the shared symmetry transform so flipped nuts retain their seating plane.
* Started gear profiles at fraction zero so reset sampling cannot extrapolate below the assembled seating plane.
* Rejected solver-reported failures during validation even when the sampled pose buffers remain finite.
* Reset collision queries triangulate mixed polygon meshes, preserving the USB-A socket cavity instead of inventing faces.
* Declared phase-aware nut insertion poses and 20-, 40-, and 60-fold gear symmetry, deriving reset and grasp frames
  from the same complete candidate transforms and removing continuous gear yaw noise.
* Centered nut and bolt profile frames on their measured thread axes and fitted both nut-face phases along the screw path.
