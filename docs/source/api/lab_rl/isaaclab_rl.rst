.. _api-isaaclab-rl:

isaaclab_rl
===========

.. automodule:: isaaclab_rl

Unified Entrypoints
-------------------

.. automodule:: isaaclab_rl.entrypoints

.. autoclass:: isaaclab_rl.entrypoints.TrainingRequest
   :members:
   :show-inheritance:

.. autoclass:: isaaclab_rl.entrypoints.PlaybackRequest
   :members:
   :show-inheritance:

.. autoclass:: isaaclab_rl.entrypoints.SimpleAgentRequest
   :members:
   :show-inheritance:

.. autofunction:: isaaclab_rl.entrypoints.train

.. autofunction:: isaaclab_rl.entrypoints.play

.. autofunction:: isaaclab_rl.entrypoints.zero_agent

.. autofunction:: isaaclab_rl.entrypoints.random_agent

.. autofunction:: isaaclab_rl.entrypoints.run_train_cli

.. autofunction:: isaaclab_rl.entrypoints.run_play_cli

.. autofunction:: isaaclab_rl.entrypoints.run_zero_agent_cli

.. autofunction:: isaaclab_rl.entrypoints.run_random_agent_cli

RL-Games Wrapper
----------------

.. automodule:: isaaclab_rl.rl_games
   :members:
   :show-inheritance:

RSL-RL Wrapper
--------------

.. automodule:: isaaclab_rl.rsl_rl
   :members:
   :imported-members:
   :show-inheritance:

Frame-history rollout storage
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``HistoryRolloutStorage`` stores one copy of each new frame and the initial
history prefix, reconstructing full histories only for selected PPO minibatches.
It preserves image dtype and oldest-to-newest ordering. Histories must repeat
the first new frame after an episode reset, matching Isaac Lab's
``CircularBuffer``. Reset indices remain storage metadata and are not policy inputs.
Use ``gather_observations`` for complete observations; the inherited
``observations`` buffer contains only non-history groups. This storage supports
feed-forward reinforcement learning policies and does not support recurrent or
distillation consumers.

.. autoclass:: isaaclab_rl.rsl_rl.history_storage.HistoryRolloutStorage
   :members:
   :show-inheritance:

SKRL Wrapper
------------

.. automodule:: isaaclab_rl.skrl
   :members:
   :show-inheritance:

Stable-Baselines3 Wrapper
-------------------------

.. automodule:: isaaclab_rl.sb3
   :members:
   :show-inheritance:
