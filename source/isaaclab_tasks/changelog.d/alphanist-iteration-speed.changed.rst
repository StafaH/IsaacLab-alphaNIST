* Reduced AlphaNIST visual training overhead with compiled GPU encoders, reused recurrent trajectory indices,
  and GPU-side PPO metric accumulation.
* Enabled captured AlphaNIST action steps by removing unused contact history and marking gaze updates graphable.
* Enabled BF16 depth encoding by default while keeping policy heads, parameters, and checkpoint layouts in FP32.
* Increased CUDA block waves for AlphaNIST mesh collisions without changing geometry, tolerances, or contact capacities.
