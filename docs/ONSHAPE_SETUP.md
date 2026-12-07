# Setting up the Onshape document for import + training

The importer is [onshape-to-robot](https://onshape-to-robot.readthedocs.io) (1.8.x). It only
looks at the **top-level assembly**: every top-level instance becomes a rigid link, every mate
named `dof_*` becomes a joint, and everything else is ignored or welded. So the trick is to give
it a small, purpose-built assembly instead of your master CAD.

## 1. Make a dedicated `SIM` assembly

Keep designing in your normal master assembly. Add a second Assembly tab named `SIM` (same
document) and insert your existing subassemblies into it. Your design workflow doesn't change.
The `SIM` tab is only the "kinematic view" of the robot, and it updates when the subassemblies do.

```
SIM (top-level assembly)                     -> URDF
├── chassis            (1st instance!)       -> base link
├── azimuth_fl / _fr / _bl / _br             -> steer links
└── wheel_fl / _fr / _bl / _br               -> wheel links
```

- **The first instance is the base link.** Insert `chassis` first and make it Fixed.
- **Subassemblies are rigid bodies.** Mates inside a subassembly are never exported. That is
  exactly what we want for gears (see section 3).
- Only 9 top-level instances. Everything else lives inside one of them.

### What goes where

| Link | Contents |
|---|---|
| `chassis` | frame, belly pan, electronics, **battery**, bumpers, the stationary module housing/plates, **both motors of every module** (stator + rotor), steering pinions, idler gears / pulleys, mechanisms not being simulated |
| `azimuth_xx` | everything that rotates when the module steers: big steering gear, fork/yoke, bevel shafts, the (non-spinning) wheel axle |
| `wheel_xx` | wheel hub, tread, the wheel-side bevel gear, anything that spins with the wheel |

In a COTS module (MK4i, MK4n, X2i, MAXSwerve), the vendor's module model is one subassembly.
Split it into three subassemblies, *module-static* (merge into chassis), *azimuth*, and *wheel*,
or use the vendor's own subassemblies if they already split it that way.

## 2. Mates in `SIM`

Per module, exactly two named mates, both **Revolute**:

| Mate name | Between | Axis |
|---|---|---|
| `dof_steer_fl` | `chassis` ↔ `azimuth_fl` | vertical, through the module's steering center |
| `dof_drive_fl` | `azimuth_fl` ↔ `wheel_fl` | the wheel axle |

…and the same for `fr`, `bl`, `br`. Joint names are the mate names minus `dof_`, and must match
`frc_swerve/config/robot.yaml:modules`. Rules:

- **Don't add limits** to these mates. `onshape/config.json` already forces `steer_*` / `drive_*`
  to continuous joints with sane velocity limits. Without that, onshape-to-robot writes ±π limits
  and a 10 rad/s velocity cap, and a 4" wheel at 5 m/s spins at about 100 rad/s.
- **Axis direction doesn't matter.** The post-processor normalizes it (steer +Z = CCW from
  above, drive + = rolling forward). Mirrored left/right modules are fine.
- Use **Fastened** (or a mate group) for anything else you need to hold in place. In
  onshape-to-robot, fastened mates merge bodies.
- Any other `dof_*` mate (intake pivot, elevator) is exported. The sim holds it rigid at its
  zero pose, so you can leave mechanisms in.

## 3. The geartrain: keep it out of the kinematics

**Do not model gear stages as joints, and do not put gear relations between `dof_` mates.**
onshape-to-robot converts a gear relation between two `dof_` mates into a URDF `<mimic>` joint.
For a swerve drivetrain that is the wrong model:

- It adds extra rigid bodies spinning at up to 6–21× wheel speed, coupled by a constraint the
  solver has to enforce every step. That costs accuracy and speed at 4096 parallel robots.
- The gear's own inertia barely matters. **The motor rotor's inertia does**, multiplied by
  ratio². For an MK4i L2 with a Kraken: 6e-5 kg·m² × 6.75² ≈ 0.0027 kg·m² at the wheel, about
  10× the wheel's own inertia. On the steer axis (×21.4²) it's about 0.028 kg·m². A gear chain
  in CAD gets this wrong, because the rotor sits inside the motor part, welded to the chassis.

Instead, every gear lives inside the rigid subassembly it rides on: pinions in `chassis`, big
steering gear in `azimuth`, wheel bevel in `wheel`. Its **mass** is counted on the right body,
and the **gearing** goes in `frc_swerve/config/robot.yaml`:

```yaml
drive: {motor: kraken_x60_foc, ratio: 6.75, couple_ratio: 3.5714, efficiency: 0.92}
steer: {motor: kraken_x60,     ratio: 21.428571, efficiency: 0.90}
```

The sim turns that into:

- **joint armature** = rotor inertia × ratio² (+ coupling term), the reflected inertia
- **motor model**: voltage → current (stator/supply limits, the way a TalonFX enforces them) →
  torque × ratio × efficiency, with battery sag and roboRIO brownout
- **azimuth↔drive coupling** (the MK4i-style bevel): turning the module with the drive motor
  held still spins the wheel. The sim applies it to the drive encoder reading and, by virtual
  work, to the torques, so the policy and estimator learn with the same coupling the real
  robot has.

If you already have gear relations in the master CAD for animation, keep them. They aren't
`dof_` mates, so the importer ignores them. Just don't create them in `SIM`. If one slips
through, the post-processor converts the mimic joint to fixed and prints a warning.

**Watch for gears on revolute mates in `SIM`.** A gear on its own revolute (non-`dof_`) mate
becomes an *orphan*, gets welded to the base link, and its mass lands on the chassis. Keep gears
inside subassemblies or fasten them.

## 4. Pose and frames

- Pose `SIM` with **every wheel pointing straight forward** (rolling along robot +X). That is
  steer angle 0. The post-processor records any remaining offset, but a clean zero pose avoids
  surprises with your real CANcoder offsets.
- Put the `chassis` subassembly's origin at the **robot center**, **X = front, Z = up**. The
  URDF base frame is that origin, and commands and odometry are about this point.
- Height doesn't matter. Spawn height comes from wheel radius and wheel-center height.

## 5. Mass properties: the part that actually needs care

onshape-to-robot pulls mass and inertia per part from Onshape's mass-properties API:

- **Assign a material to every part.** Unassigned parts are massless and only produce a warning.
- **Override mass on purchased parts** whose CAD is hollow or simplified: motors (Kraken X60 ≈
  0.54 kg), battery (≈ 5.9 kg with leads), PDH, roboRIO, wheels, bumpers (≈ 6–7 kg with cover).
- Compare the import printout (`total mass`) with the scale. It should be within ~1 kg of your
  real robot with bumpers and battery. The sim also randomizes chassis mass ±(10–15)% and CoM
  ±6 cm, but the nominal value should be right.
- The `ignore` list in `onshape/config.json` drops fasteners from geometry only. Their mass is
  still counted.

## 6. Geometry and collisions

- Visual meshes are only for rendering: `merge_stls` + `simplify_stls` keep them small.
- **Collisions are replaced** by the post-processor: a sphere per wheel at the wheel center
  (smooth rolling, no faceting) and a box for the bumpers (size in `robot.yaml:robot.bumper`).
  You don't need to clean up collision geometry in CAD.
- Set `wheel.radius` in `robot.yaml` to the **worn** tread radius you actually run.

## 7. Configurations and versions

- If your document uses Configurations (e.g. a `Sim` config that suppresses wiring), put
  `"configuration": "Config=Sim"` in `onshape/config.json`.
- For training runs you want to reproduce, point `url` at a **named version**
  (`/v/<version_id>/`) instead of the workspace (`/w/`). The URDF is then pinned to that CAD.

## 8. Import

```bash
cp onshape/.env.example onshape/.env      # add API keys from https://dev-portal.onshape.com/keys
# edit onshape/config.json: url -> your SIM assembly
python scripts/import_onshape.py          # fetch + post-process; prints mass, module positions, warnings
python scripts/check_env.py --num_envs 4  # look at it in Isaac with the classical controller
```

Checklist when the import prints warnings:

| Warning | Fix |
|---|---|
| `joint 'steer_fl' not in URDF` | mate not named `dof_steer_fl`, or it's inside a subassembly |
| `steer axis ... is not vertical` | mate connector on the wrong face, or chassis frame Z isn't up |
| `wheel not pointing forward` | pose `SIM` with wheels along +X (or accept the recorded offset) |
| `mimics ... made FIXED` | remove gear relations between `dof_` mates in `SIM` |
| `total mass looks low` | materials or mass overrides missing |
| `wheel centers are at different heights` | module mounted at the wrong height in `SIM` |
