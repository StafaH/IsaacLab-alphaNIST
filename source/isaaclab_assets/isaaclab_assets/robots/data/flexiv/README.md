# Calibrated Rizon4s with GN01 and physics SysID results

Open `rizon4s_mr8424_sysid.usda` to load the full arm and gripper shown in the
Newton preview. Its local base, `rizon4s_mr8424.usd`, contains the flattened
calibrated Rizon4s-063867 assembly. No external geometry downloads are required.
The original tool record names the gripper **Flexiv-GN01**. Its USD prim is
`/Rizon4s/Grav_gripper`.

## Applied properties and residual result data

Each arm joint has double-precision `sysid:*` attributes, in SI units:

```text
tau_applied = tau_command - load_bias_nm
             - viscous_nm_s_rad * qdot
             - coulomb_nm * tanh(qdot / coulomb_smoothing_rad_s)
             - load_stiffness_nm_rad * (q - load_reference_q_rad)
```

Added rotor inertia is also authored as native `newton:armature` and
`physxJoint:armature` in kg m^2. Viscous damping is authored as native
`newton:damping`, converted from N m s/rad to USD's N m s/degree. Arm PD drives
are zeroed for effort-driven use. The asset preserves the gripper geometry and
drive properties and the calibrated arm joint frames. The two right-side gripper
followers reference the primary finger drive directly, with equivalent gear
ratios and offsets, for the pinned Newton importer.

**The bias, spring load and smooth Coulomb attributes are executed by the
included `FlexivSysidResidual` consumer, not by standard USD loaders.** The
consumer applies these three terms at every physics step, leaving the viscous
term to native Newton damping. Dry joint friction is not an exact substitute
for the fitted smooth friction. Existing
generic Flexiv Python configurations are unchanged and do not select this
asset; they override armature and gains and should not be used as-is with it.

## Run with the runtime consumer

From the repository root in its Newton-enabled environment:

```bash
uv run python examples/assets/flexiv_sysid.py --headless --steps 100
uv run python examples/assets/flexiv_sysid.py
```

The second command opens Newton GL. The example holds near the reference pose
with an illustrative joint-space controller and zero gravity, approximating
firmware gravity compensation. It is a runtime smoke example, not recorded
trajectory replay or the original Cartesian SRL controller. It uses a 1 ms
implicitfast step and the source fit's solver iteration counts. It imports
the whole assembly, including the gripper; contacts are disabled.

To use an existing native Newton effort controller, create
`FlexivSysidResidual(stage, model)` after loading `FLEXIV_SYSID_USD_PATH`, both
importable from `isaaclab_assets.robots.flexiv_sysid`. Call
`consumer.apply(state, control, command)` before **every** solver step.
`command` must be a separate Warp float32 array in model DOF order on the model
device. Arm effort is overwritten with command minus residual load; gripper
efforts are left unchanged. The constructor rejects missing parameters or
changed native damping/armature. The consumer supports one matching assembly
with unchanged joint paths, not replicated scenes or the Lab actuator API.
Use the repository's pinned Newton environment.

## Run with native SRL Cartesian control

Build the CPU SRL replay library using the **Build** instructions in the
source Isaac checkout's
`ros_ws/src/isaac_ros_manipulation/isaac_ros_manipulation_flexiv_pickup/docs/SIMULATION_ROBOT.md`.
The replay build uses SRL 0.12.0 at revision
`32c1bf5ae65b234e649fda4ede2b517d24755d2b`. Keep its generated
`source-manifest.json` beside `libplant_native_srl.so` and make the native
dependencies available to the dynamic loader in the Newton environment.
Set `FLEXIV_PROFILE_DIR` to `examples/srl_response/robot/rizon4s_063867` inside
that source package and `SRL_NATIVE_DIR` to the native build directory.

```bash
uv run python examples/assets/flexiv_sysid.py --headless --steps 2000 \
  --srl-library "$SRL_NATIVE_DIR/libplant_native_srl.so" \
  --srl-profile "$FLEXIV_PROFILE_DIR/profile.json" \
  --srl-urdf "$FLEXIV_PROFILE_DIR/rizon4s_063867_payload.urdf"
```

SRL receives the simulated joint state and TCP pose, computed from the simulated
flange and the profile's tool offset. At reset, the example checks this pose
against the calibrated controller URDF within 10 µm and 0.1 mrad. It commands a
10 mm Cartesian excursion and sends filtered joint torques through the SysID
consumer. The example reports RMS and peak simulated TCP position error. Pass
`--srl-max-tcp-error-mm` to enforce a peak tolerance for the run. The adapter checks
the URDF hash and SRL source revision against the profile. The trajectory is a
synthetic closed-loop exercise using the 063867 replay controller profile.

## Fit provenance and transfer scope

The selected results were fitted on **Rizon4s-063459**, using the stock Rizon4s
with Grav USD as the plant. The confirmed assembly has **Rizon4s-063867**
kinematic calibration. The USD records these identities separately. Applying
the parameters to this calibrated assembly is a transfer, not a validated
SysID fit of robot 063867. No kinematic or inertial properties have been refit.

The source plant SHA-256 is
`e1ab1815dad108cae462a28bc0cc4f378b49998f2b9954a1b9c0da31bcf6d840`.
The source calibrated layer SHA-256 is
`b34f36029e96c866041f92be42477e0911a02028e54b11acef806d00164911e6`.
The USD includes hashes for both original inputs and its local flattened base.

These values describe effective residual loads with firmware gravity/friction
compensation enabled, not replacement controller gains or independently
measured motor properties. The manifest's Cartesian stiffness, damping ratios,
and nullspace gains are controller provenance; they are not joint PD gains.
The latest fit used 39 captures, 55 generations and a 1 ms Newton MuJoCo Warp
implicitfast simulation, with 10 solver and 4 line-search iterations. Its source
manifest does not contain held-out validation metrics. Viewing the asset alone
does not reproduce that evaluation or establish transfer accuracy.
