Changed
^^^^^^^

* Changed the Franka articulation used by ``IsaacContrib-Factory-Franka`` and
  ``IsaacContrib-Factory-Variant-Franka`` to a MuJoCo USD Converter build of the robot, exposed as
  ``FRANKA_USD_PATH``. Unlike the stock asset it carries a ``Physics`` variant set
  (``mujoco``/``physics``/``physx``), so the MuJoCo-authored joint and actuator attributes are
  available to the Newton/MJWarp backend. Both the PhysX and Newton configurations reference it.
