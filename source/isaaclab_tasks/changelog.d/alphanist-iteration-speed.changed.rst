* Reduced AlphaNIST visual training overhead with compiled GPU encoders, reused recurrent trajectory indices,
  and GPU-side PPO metric accumulation.
* Enabled captured AlphaNIST action steps by removing unused contact history and marking gaze updates graphable.
* Added optional BF16 depth encoding while keeping policy heads, parameters, and checkpoint layouts in FP32.
