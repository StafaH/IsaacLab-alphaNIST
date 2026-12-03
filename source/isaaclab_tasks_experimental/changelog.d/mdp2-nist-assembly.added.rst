* Added ``Isaac-Factory-Variant-Franka-MDP2``, the MDP2 counterpart of ``IsaacContrib-Factory-Variant-Franka``: a
  Franka assembles one of 19 NIST parts per world, with Warp terms and reset states that MDP2's
  ``reset_to_states`` generates per assembly and samples by success rate, with the reset strategies balanced over the
  assemblies as MDP1's reset accumulator does.
