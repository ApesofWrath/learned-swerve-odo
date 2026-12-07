# FRC swerve: controller + estimator training in Isaac Lab

Isaac Sim 6.0.1 / Isaac Lab 3.0 (`~/env_isaaclab`, `~/IsaacLab`), PhysX backend.

**Default robot:** a 26" × 26" drivetrain on WCP Swerve X2St modules with a CTRE Pigeon 2.0,
ballasted to 130 lb (`frc_swerve/config/drivetrain_x2st.yaml` → `scripts/build_drivetrain.py`),
with **configurable robot parameters** (`RobotSpec` in `frc_swerve/robot/spec.py` and COTS presets in
`frc_swerve/config/presets.yaml`) supporting arbitrary rectangular or asymmetric wheelbases, wheel
sizes, drive/steer ratios, coupling factors, motor types, masses, CG heights, off-center IMUs, and
bumper heights/clearances—all handled by a **single universal learned estimator** (`UniversalEstimatorGRU`).
- Baseline X2St modules: X2 ratio set with the 18t pinion, 4.67:1 drive and 25.9:1 steer, with Kraken X60
  drive and Kraken X44 steer motors, both run with FOC (Phoenix Pro).
- Wheels: 3.5" molded high-grip, giving 18.9 ft/s free speed with FOC (19.63 ft/s without FOC,
  matching WCP's table).
- Current limits: drive 80 A stator / 40 A supply, steer 40 A stator / 30 A supply.
- Mass: components total 25.5 lb, so ballast is 104.5 lb (20"×20" block on the belly pan),
  giving a 4.4" CG height.
Robot comes from procedural `RobotSpec` generation or Onshape via onshape-to-robot; the field is FRC carpet
(Shaw Philadelphia Commercial *Neyland II 20*, 66561 Medallion).

```
onshape/config.json        onshape-to-robot settings (point it at your SIM assembly)
docs/
  ONSHAPE_SETUP.md         how to structure the Onshape document (read this first)
  RESULTS.md               controller + estimator ablation & multi-robot benchmark log
  WPILIB_2027.md           2027 WPILib (org.wpilib.*) & CTRE Phoenix 6 drop-in deployment guide
frc_swerve/config/
  robot.yaml               default single-robot geartrain, motors, current limits, sensors, battery, timing
  presets.yaml             COTS swerve presets (X2St, MK4i L1/L2, MK4n 30x24, MAXSwerve 3", X2i low, asymmetric)
  motors.yaml              FRC motor constants (Kraken X60/X44, Falcon, NEO, Vortex, NEO 550)
  carpet.yaml              carpet contact model + tread/bumper friction ranges
frc_swerve/importer/       URDF post-processor (axes, zero offsets, collisions, gear mimics)
frc_swerve/robot/          RobotSpec, procedural URDF builder, vectorized drivetrain + CAN FD bus
frc_swerve/tasks/          FRC-Swerve-Velocity-v0 env (single-robot or multi-robot bank) + PPO config
frc_swerve/estimator/      UniversalEstimatorGRU (+ zero-cost .bind() export), legacy EstimatorGRU, fp16/int8 quant
frc_swerve/deploy/         RobotPy 2027 drop-in runtime, TunerConstants.java parser, and bundle exporter
wpilib2027/                2027 WPILib Java (org.wpilib.*) + CTRE Phoenix 6 drop-in odometry & pose estimator
pretrained/universal_512x2/ calibrated universal 512x2 GRU checkpoint (TorchScript, ONNX, state_dict, meta.yaml)
scripts/                   build, import, check, train, eval_{estimator,lane,wall,policy}, calibrate, quantize, export_wpilib2027
tests/                     automated Python + Java cross-language parity & vision-fusion test suite
assets/
  robot/                   default X2St post-processed URDF + robot_meta.yaml
  presets/                 built URDF + USD assets for each COTS preset
  robot_bank/              Sobol-sampled heterogeneous robot bank (variant_00..N) for parallel multi-robot sim
```

## Setup (done once)

```bash
source ~/env_isaaclab/bin/activate
pip install -e . --no-deps            # already installed; onshape-to-robot + pymeshlab too
export OMNI_KIT_ACCEPT_EULA=YES       # also in ~/.bashrc; the scripts set it themselves
```

## Workflow

```bash
# 1a. default robot, named COTS presets, or a Sobol-sampled multi-robot bank
python scripts/build_drivetrain.py                                      # default X2St from drivetrain_x2st.yaml
python scripts/build_drivetrain.py --all_presets                        # build all presets in presets.yaml
python scripts/build_drivetrain.py --bank assets/robot_bank --num_variants 16
python scripts/import_onshape.py                                        # alternative: import CAD from Onshape

# 2. sanity check with the classical inverse-kinematics controller (default or any preset / bank)
python scripts/check_env.py --num_envs 256 --headless
python scripts/check_env.py --num_envs 256 --headless env.robot_spec=mk4n_l3_30x24
python scripts/check_env.py --num_envs 256 --headless env.robot_bank=assets/robot_bank

# 3. universal estimator across diverse robots (512x2 GRU, physics-canonicalized + RobotSpec-conditioned)
python scripts/train_estimator.py --headless --num_envs 1024 --steps 1500 \
    env.robot_bank=assets/robot_bank --save_data logs/tmp/u_flat.pt
python scripts/train_estimator.py --headless --num_envs 1024 --steps 1500 \
    env.robot_bank=assets/robot_bank env.field_course=true --save_data logs/tmp/u_course.pt
python scripts/train_estimator.py --train_only --extra_data logs/tmp/u_flat.pt,logs/tmp/u_course.pt \
    --configs 512x2 --iters 40000 --lr 3e-4 --p_noise 0.40 --amp fp16
python scripts/calibrate_estimator.py --headless --estimator_dir logs/estimator/<U> env.robot_bank=assets/robot_bank

# 4. bind the universal estimator to a specific robot (folds RobotEncoder + FiLM into biases/weights -> 0 overhead)
#    and export fp32 / fp16 / int8 ONNX + TorchScript for the Raspberry Pi 5
python scripts/quantize_estimator.py --estimator_dir logs/estimator/<U>_cal --bind_spec mk4n_l3_30x24

# 5. evaluate on any preset, custom spec YAML, or heterogeneous robot bank
python scripts/eval_estimator.py --headless --estimator logs/estimator/<U>_cal/estimator.pt env.robot_spec=mk4n_l3_30x24
python scripts/eval_lane.py --headless --estimators logs/estimator/<U>_cal/estimator.pt env.robot_spec=x2i_27x27_low
python scripts/eval_wall.py --headless --estimators logs/estimator/<U>_cal/estimator.pt env.robot_bank=assets/robot_bank

# 6. export a 2027 WPILib / CTRE Phoenix 6 drop-in bundle (from pretrained/universal_512x2 + preset, YAML, or TunerConstants.java; see docs/WPILIB_2027.md)
python scripts/export_wpilib2027.py --estimator_dir pretrained/universal_512x2 --preset mk4n_l3_30x24 \
    --out_dir path/to/robot/src/main/deploy/swerve_estimator

# 7. RL controller with an estimator in the loop (GRU actor, 50 Hz)
scripts/train.sh --num_envs 4096 --max_iterations 2500 env.estimator_path=$PWD/logs/estimator/<U>_cal/estimator.pt
python scripts/eval_policy.py --headless --checkpoint logs/rsl_rl/frc_swerve_velocity/<run>/model_<N>.pt \
    env.estimator_path=$PWD/logs/estimator/<U>_cal/estimator.pt
```

Hydra overrides go straight through, e.g. `env.robot_spec=maxswerve_24x24`, `env.robot_bank=assets/robot_bank`,
`scripts/train.sh env.action_mode=voltage env.residual=false`, or `env.scene.num_envs=1024`.

## What is simulated

**Controller.** A Raspberry Pi 5 (SystemCore class) is the robot controller with CANivore / CAN FD
buses attached directly. It runs estimator → policy → TalonFX requests every 20 ms tick (50 Hz).
Compute is tiny: the analytically bound universal 512×2 estimator runs in ~0.20 ms (`fp32`) or
~0.13 ms (`int8`) single-threaded in ONNX Runtime (< 1.2% of the 20 ms budget).

**Timing.** 1 kHz physics (the TalonFX loop rate), 50 Hz control loop on the Pi.

**CANivore / CAN FD** (`robot.yaml:can`, Phoenix 6 defaults).
- **Feedback rates:** each device streams at its own rate with a random clock phase. Drive/steer
  TalonFX and Pigeon yaw rate at 250 Hz (CTRE swerve odometry on CAN FD); CANcoder and Pigeon
  acceleration at 100 Hz.
- **Feedback latency:** frames take 1–3 ms to reach the robot controller (SystemCore). The policy sees
  sample-and-hold values that are latency + up to one period old.
- **Commands:** reach each TalonFX after 1–3 ms. Half the devices wait up to one 10 ms resend
  period, because Phoenix's default UpdateFreqHz = 100 and immediate send on `setControl` is
  undocumented.
- **Module setpoints and coupling compensation** are computed in robot code from that latent
  feedback.
- **Steer feedback:** `fused_cancoder` (default, Pro), `sync_cancoder` (Pro) or
  `remote_cancoder` (free); override with `env.steer_feedback=...`.
- **Robot code to match:** set the CANcoder to 250 Hz, and use `.withUpdateFreqHz(0)` on control
  requests (then set `control_resend_prob: 0`).

**Geartrain and backlash** (`robot.yaml:geartrain`).
- Each motor rotor is its own inertia, coupled to its joint through a gear mesh with backlash
  (randomized per module: drive 0.3–1.7° at the wheel, steer 0.2–0.9° at the azimuth) and
  finite stiffness.
- TalonFX encoders measure the rotor, upstream of the lash; the X2St CANcoder measures the
  azimuth, downstream. So encoders and outputs disagree on reversals, and lash closes with
  realistic impacts.

**Drivetrain.** The articulation only has the 8 output joints. Everything between motor and joint
is in `frc_swerve/robot/drivetrain.py` (vectorized per environment and TorchScript-fused):
- DC motor electrical model, with stator and supply current limits enforced the way a TalonFX
  does it (by duty cycle)
- 4-quadrant dissipative gear-mesh efficiency (motoring vs backdriving/braking)
- explicit motor rotor inertia integrated at 2 kHz upstream of gear backlash, with only downstream
  gear/shaft inertia (`gear_inertia`) placed on the PhysX joint armature
- MK4i/MK4n/X2-style azimuth↔drive coupling (positive, negative, or zero), applied to both the
  encoder reading and the mesh torques
- physics-scaled TalonFX loop gains and explicit co-simulation Courant stability bounds across
  arbitrary wheel sizes, gear ratios, and motor types
- battery internal resistance and sag, plus controller brownout cutout/recovery

**Action modes.**
- `module` (default): per-module velocity vectors executed by simulated TalonFX loops, plus
  4 drive feedforward actions (`drive_feedforward`). The feedforward is added to the velocity
  loop as `VelocityTorqueCurrentFOC.FeedForward`, up to ±40 A, which lets the policy do traction
  control. It is a residual on top of inverse kinematics, so training starts from a working
  controller and the result deploys on a real robot unchanged.
  - With `control_output: torque_current_foc` (default, `robot.yaml`), the loops are
    VelocityTorqueCurrentFOC (drive) and PositionTorqueCurrentFOC (steer). They command stator
    current, which the FOC current loop tracks while the bus has voltage headroom over back-EMF.
  - With `control_output: voltage`, the loops are VelocityVoltage and PositionVoltage.
  - Gains for both are in `robot.yaml` (`controller.torque_current` / `controller.voltage`).
- `voltage`: raw motor volts.

**Commands.**
- 90% are field-relative (vx, vy, ω), the way drivers and auto paths command a robot, rotated
  into the robot frame for the policy. The rest are robot-relative with v·ω capped.
- Mix of step changes and slew-limited ramps.

**Carpet** (`carpet.yaml`).
- Friction coefficient: the tread value, randomized per wheel within measured FRC ranges.
- Compliant contact for pile compression, about 1.5 mm sink.
- Rolling resistance, azimuth scrub torque, and pile-direction drag scaled by actual per-wheel
  vertical contact forces (`ContactSensor`s on all 4 wheels, dropping to zero when a wheel is airborne
  over a BUMP or cable protector).

**Domain randomization.** Tread and sail-cloth bumper friction, chassis mass and CoM, motor constants
(±5%), gear efficiency, battery voltage and resistance, gyro/accelerometer bias and noise, off-center
Pigeon 2 lever-arm kinematics (`α × r + ω × (ω × r)`), CAN FD frame phase and latency, defense bumps,
and optional per-episode drivetrain/spec randomization (`env.robot_bank` / `env.spec_jitter`).

**Observations.**
- Actor (GRU, only what the robot controller has): command, CANcoder angles, motor encoders
  (velocity and position delta per tick), Pigeon2 (rates/gravity/lever-arm-compensated accel),
  bus voltage, last action, and the estimator's velocity, uncertainty and slip outputs.
- Critic: additionally gets true velocity, per-module slip, currents and wheel speeds.

**Estimator.** Two architectures in `frc_swerve/estimator/model.py`:
- **`UniversalEstimatorGRU` (`--arch universal`, default):** a single multi-robot GRU handling arbitrary
  robot configurations:
  - *Physics-canonicalized inputs (`in_dim = 68`):* decoupled instantaneous & tick-averaged linear wheel
    speeds `[m/s]`, exact closed-form least-squares swerve FK for arbitrary/asymmetric 4-module layouts,
    rotational-slip discrepancy `(ω_fk − ω_gyro)`, per-module rigid-body kinematic discrepancy
    `(v_i − v_odo)`, lever-arm-compensated IMU `Δv`, weight-normalized tractive force
    `(K_t I N_d / r_w) / (m g / 4)` and steer scrub effort, plus linear velocity commands `[m/s]`.
  - *Static robot conditioning (`param_dim = 16`):* `RobotEncoder(p)` conditions the GRU input gates,
    modulates the top GRU hidden state via FiLM `(γ, β)`, and feeds the MLP head using module coordinates,
    wheel radius, bumper dimensions/clearance, mass, CG height, and `couple / drive_ratio`.
  - *Zero-overhead robot binding (`.bind(p)` / `--bind_spec`):* folds `RobotEncoder`, GRU conditioning,
    and FiLM analytically into standard `GRUCell` + `Linear` weights/biases at export time, producing
    the exact 2-input `(x, h_in) → (y, h_out)` TorchScript/ONNX interface (`fp32`, `fp16`, `int8`) with
    zero runtime conditioning FLOPs.
- **`EstimatorGRU` (`--arch legacy`):** single-robot estimator (`in_dim = 53`) preserved for backward
  compatibility with existing single-robot checkpoints.
- Both output chassis velocity `(vx, vy, ω)`, calibrated log-variances for Kalman fusion with vision,
  and per-module slip logits.

## Calibrate before trusting sim-to-real

Numbers marked as estimates in the YAML files that matter most:
1. tread friction coefficient on carpet: do a pull test
2. motor `rotor_inertia`
3. `rolling_resistance` and `scrub_coeff`: coast-down and in-place spin tests
4. battery `internal_resistance`: log voltage vs current in a match
5. carpet compliance

Log the real robot (AdvantageKit/Hoot), replay the same commands in sim, and compare.
