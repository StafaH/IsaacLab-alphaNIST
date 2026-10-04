Factory reset-bank experiments
==============================

The Factory variant reset accumulator supports optional parameters in
``env.events.reset_strategies.params``. Defaults preserve the existing collection and sampling behavior.

* ``reset_bank_save_path`` saves the validated table after collection or loading.
* ``reset_bank_path`` loads a saved table instead of collecting one. Labels, asset
  layout, joint ordering, dimensions, finite states, and cell indices are checked.
* ``reset_bank_seed`` isolates Torch, NumPy, and Python random number generators
  during collection and restores them afterward. The distributed rank is added
  to this seed. This does not make simulation execution deterministic.
* ``uniform_cell_mix`` mixes the adaptive distribution with uniform sampling over
  populated reset-category/asset cells, after marginal balancing. Within the
  uniform component, states in the selected cell are sampled uniformly. A value
  of 0.1 gives each populated cell at least ``0.1 / number_of_populated_cells``
  of the reset probability. Empty cells cannot receive coverage.

* ``joint_cell_balance`` assigns equal probability to populated assets within
  each category, while retaining adaptive sampling within each cell.
* ``reset_label_weights`` specifies positive weights for every category by name
  when joint balancing is enabled. The uniform mixture respects these weights.
  Omit this mapping for equal category probabilities. CLI mappings use Python
  literal syntax with quoted keys, for example
  ``"env.events.reset_strategies.params.reset_label_weights={'grasped_near_goal':0.45,'start_near_assembled':0.45,'start_assembled':0.1}"``.

Paths support ``{rank}`` substitution. Each distributed rank needs its own bank.
For example::

    env.events.reset_strategies.params.reset_bank_seed=1001
    'env.events.reset_strategies.params.reset_bank_save_path=/path/bank_{rank}.pt'
    env.events.reset_strategies.params.uniform_cell_mix=0.1

Bank files contain origin-relative physical states, integer cell assignments,
ordered labels, scene layout, and the requested generation seed. They do not
contain policy weights, simulator internal state, sampler RNG state, or success
monitor history; loading a bank alone is not an exact training continuation.
Keep the environment configuration and asset/container version with the banks.

Additional heatmaps report episode starts, transitions in completed episodes,
and steps since each cell was last sampled. Counts are local to each rank and
exclude transitions in unfinished episodes. Initial randomized episode lengths
can affect the completed-step diagnostic when the runner enables that option.

For controlled comparisons, vary bank generation and policy initialization
independently, verify initial policy hashes, and evaluate every policy on the
same held-out balanced bank. Training success heatmaps use the sampled training
states and are not a substitute for held-out evaluation.
