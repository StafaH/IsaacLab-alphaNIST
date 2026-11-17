AlphaNIST evaluation
====================

This private snapshot contains the Factory variant task, its checkpoint, and
its local Franka robot. Newton and MuJoCo Warp are pinned by commit in
``pyproject.toml`` and ``uv.lock`` to the matching private repositories:

* https://github.com/ooctipus/Newton-alphaNIST
* https://github.com/ooctipus/Mujoco-warp-alphaNIST

Published source revisions
--------------------------

* Isaac Lab base: ``a6324ada5f49132564c2ea87f216d386690fee8e`` (plus this bundle).
* Newton source: ``eadb3978d7d944598a8a7ebaaa439220bcb0ef1d``; private snapshot
  ``eb75a463e50a8cedfe03f14269e2930acfdc5872`` has the identical source tree.
* MuJoCo Warp: ``9ed5b8b9c290ad19fcd571255bd97b684e5426e7``.

Isaac Lab and Newton are published as source snapshots. Their original
working branches remain available in the existing development repositories.

Install
-------

Use a Linux machine with an NVIDIA GPU compatible with the locked CUDA 13
PyTorch build. Install Git, Git LFS, GitHub CLI, and uv first. Your GitHub
account must have access to all three private repositories. Authenticate once::

    gh auth login
    gh auth setup-git
    git lfs install

Clone and install::

    git clone https://github.com/ooctipus/IsaacLab-alphaNIST.git
    cd IsaacLab-alphaNIST
    git lfs pull
    uv sync --locked

uv retrieves the pinned Newton and MuJoCo Warp repositories automatically;
separate checkouts are unnecessary. The first simulation run also downloads
standard NVIDIA Factory assembly, table, and scene assets. Only the Franka
robot and checkpoint are bundled here.

Evaluate success
----------------

Run five completed episodes per environment (640 episodes total)::

    uv run --no-sync alphanist-eval --visualizer none

The evaluator defaults to the bundled checkpoint, 128 environments, seed 42,
and the task's play-mode reset sampling. It prints the success rate and writes
per-variant counts, termination counts, and elapsed time to
``logs/alphanist/evaluation.json``. Evaluation ends once every environment has
completed its episode quota. To change the seed or output::

    uv run --no-sync alphanist-eval \
        --visualizer none --seed 43 --episodes_per_env 5 \
        --output logs/alphanist/seed43.json

For a smaller run when GPU memory is shared with other jobs::

    uv run --no-sync alphanist-eval \
        --visualizer none --num_envs 32 \
        env.sim.physics.collision_cfg.rigid_contact_max=100000

This runs 160 episodes and reduces the contact-buffer allocation.

Watch the policy
----------------

On a machine with an available display, run::

    uv run --no-sync isaaclab play \
        --task IsaacContrib-Factory-Variant-Franka --rl_library rsl_rl \
        --visualizer newton_gl --num_envs 128 \
        --checkpoint source/isaaclab_tasks/isaaclab_tasks/contrib/nist/checkpoints/model_27000.pt

Press Ctrl+C to stop interactive playback. The finite evaluator can also use
``--visualizer newton_gl`` when a display is available.

Bundled inputs
--------------

The checkpoint lives in
``source/isaaclab_tasks/isaaclab_tasks/contrib/nist/checkpoints/model_27000.pt``.
Its SHA-256 is
``cd6247e867f2f09fc372e43af44939e5355fcc7b6ad0458c9b507cf65b1e5e64``.

The robot lives in the same task's ``assets/FrankaEmika`` directory.
``franka_panda_alphanist.usda`` references ``franka_panda.usda`` using a
relative path and preserves the two explicit finger equality constraints
used in the validated rebased setup. Geometry, materials, and payloads are
included. The Newton robot configuration selects this local asset by default.

Both the checkpoint and USD files use Git LFS. A pointer file in place of the
checkpoint or robot means ``git lfs pull`` has not completed successfully.
