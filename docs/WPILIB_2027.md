# WPILib 2027 & CTRE Phoenix 6 Drop-In Deployment Guide

This guide covers exporting a robot-bound `UniversalEstimatorGRU` bundle and dropping it directly into a **2027 WPILib (`org.wpilib.*`)**, **RobotPy 2027 (`wpimath`)**, or **CTRE Phoenix 6 (`com.ctre.phoenix6.*`)** swerve project on **SystemCore**.

---

## 1. Exporting a Robot-Bound Bundle

At export time, `scripts/export_wpilib2027.py` analytically folds your robot's static 16-parameter morphology vector `p` (`RobotSpec`: module `(x, y)` coordinates, wheel radius, drive/steer/coupling ratios, bumper geometry, mass, CG height) into standard `GRUCell` + `Linear` weights (`BoundUniversalEstimator`). This eliminates all runtime conditioning overhead while matching the full 3-input universal checkpoint to `< 1e-6` m/s.

### Option A: Export directly from Phoenix Tuner X `TunerConstants.java`

```bash
~/env_isaaclab/bin/python scripts/export_wpilib2027.py \
    --estimator_dir pretrained/universal_512x2 \
    --tuner_constants path/to/robot/src/main/java/frc/robot/generated/TunerConstants.java \
    --mass_lb 134.0 \
    --bumper_z_in 2.0 \
    --cg_z_in 6.5 \
    --imu_xyz_in -2.0 1.5 3.8 \
    --out_dir path/to/robot/src/main/deploy/swerve_estimator
```

### Option B: Export from a `RobotSpec` preset or YAML file

```bash
# Built-in preset (see frc_swerve/config/presets.yaml):
~/env_isaaclab/bin/python scripts/export_wpilib2027.py \
    --estimator_dir pretrained/universal_512x2 \
    --preset mk4n_l3_30x24 \
    --out_dir path/to/robot/src/main/deploy/swerve_estimator

# Custom YAML specification:
~/env_isaaclab/bin/python scripts/export_wpilib2027.py \
    --estimator_dir pretrained/universal_512x2 \
    --spec_yaml my_robot.yaml \
    --out_dir path/to/robot/src/main/deploy/swerve_estimator
```

### Exported Bundle Contents (`src/main/deploy/swerve_estimator/`)

| File | Description |
|---|---|
| `robot_estimator.json` | Complete `RobotSpec`, module coordinates, motor $K_t$, coupling ratio, IMU lever arm, and model dimensions |
| `estimator.bin` | Compact little-endian float32 weight file for `NativeFloatEstimatorBackend` (zero JNI dependencies) |
| `estimator.onnx` | Bound fp32 ONNX graph `(x [1,68], h_in [1,1026]) -> (y [1,10], h_out [1,1026])` |
| `estimator_int8.onnx` | Dynamic per-channel int8 ONNX graph (~2.7 MB) for `OnnxEstimatorBackend` on SystemCore ARM64 |
| `golden_io.json` | 200-tick PyTorch golden sensor/action/output trajectory for automated target self-test |

---

## 2. Adding the Library to a 2027 Robot Project

- **Java (`org.wpilib.*`)**: Copy `wpilib2027/src/main/java/frc/swerve/estimator/` into your robot project's `src/main/java/frc/swerve/estimator/` (zero external dependencies required when using `NativeFloatEstimatorBackend`; add `com.microsoft.onnxruntime:onnxruntime:1.20.0` in `build.gradle` if using `OnnxEstimatorBackend`).
- **Python (`RobotPy 2027`)**: Copy `frc_swerve/deploy/runtime.py` (or install `frc_swerve`) onto SystemCore alongside your exported `deploy/swerve_estimator/` folder.

---

## 3. Drop-In #1: `SwerveDriveOdometry` $\rightarrow$ `LearnedSwerveOdometry`

Replaces `org.wpilib.math.kinematics.SwerveDriveOdometry` with 100% method parity (`update`, `resetPosition`, `resetPose`, `resetTranslation`, `resetRotation`, `getPoseMeters`), plus velocity uncertainty and per-module slip detection.

### Java (`org.wpilib.*`)

```java
import frc.swerve.estimator.LearnedSwerveOdometry;
import java.nio.file.Path;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.kinematics.ChassisVelocities;
import org.wpilib.system.Filesystem;

Path modelDir = Filesystem.getDeployDirectory().toPath().resolve("swerve_estimator");

// Exact SwerveDriveOdometry constructor signature + deploy path:
LearnedSwerveOdometry m_odometry = new LearnedSwerveOdometry(
    m_kinematics,
    m_gyro.getRotation2d(),
    getModulePositions(),
    Pose2d.kZero,
    modelDir
);

// Periodic 50 Hz loop:
// Optional progressive enrichment before update() (wire as many signals as available):
m_odometry
    .setMotorCurrents(driveCurrentsAmps, steerCurrentsAmps, vBusVolts)
    .setCommandedVelocities(desiredChassisVelocities);

Pose2d pose = m_odometry.update(m_gyro.getRotation2d(), getModulePositions());
ChassisVelocities bodyVel = m_odometry.getEstimatedVelocities();
boolean flSlipping = m_odometry.isModuleSlipping(0);
```

### RobotPy 2027

```python
from pathlib import Path
import wpilib
from frc_swerve.deploy.runtime import LearnedSwerveOdometry

deploy_dir = Path(wpilib.getDeployDirectory()) / "swerve_estimator"
odometry = LearnedSwerveOdometry(
    kinematics,
    gyro.getRotation2d(),
    get_module_positions(),
    initialPose,
    deploy_dir=deploy_dir,
)

# Periodic 50 Hz loop:
odometry.set_motor_currents(drive_currents_a, steer_currents_a, v_bus_v)
odometry.set_commanded_velocities(target_module_states)
pose = odometry.update(gyro.getRotation2d(), get_module_positions())
vel = odometry.getEstimatedVelocities()
```

---

## 4. Drop-In #2: `SwerveDrivePoseEstimator` $\rightarrow$ `LearnedSwervePoseEstimator`

Replaces `org.wpilib.math.estimator.SwerveDrivePoseEstimator` for fusing **PhotonVision** or **Limelight** AprilTag measurements.

**Dynamic-Covariance Innovation:** Classical `SwerveDrivePoseEstimator` uses fixed `stateStdDevs`, forcing an unpleasant compromise: low `stateStdDevs` ignores AprilTags after a wall slam or BUMP, while high `stateStdDevs` makes clean-carpet autonomous paths jittery. `LearnedSwervePoseEstimator` rotates the GRU's calibrated per-tick $(\sigma_{v_x}, \sigma_{v_y})$ and slip probabilities into an anisotropic $2\times 2$ field covariance along a 1.5 s ring buffer:
- **Clean carpet** ($\sigma_v \approx 2.5\text{ cm/s}$, $p_{\text{slip}} \approx 0$): pose covariance stays tight, smoothing noisy multi-meter AprilTag jitter.
- **Wall impact / defender push / BUMP** ($\sigma_v$ and $p_{\text{slip}}$ spike): pose covariance expands along the slip direction so the next latency-compensated AprilTag frame snaps the pose back immediately and replays subsequent odometry twists cleanly.

### Java (`org.wpilib.*` + PhotonVision / Limelight)

```java
import frc.swerve.estimator.LearnedSwervePoseEstimator;
import java.nio.file.Path;
import org.wpilib.math.VecBuilder;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.system.Filesystem;
import org.wpilib.system.Timer;

Path modelDir = Filesystem.getDeployDirectory().toPath().resolve("swerve_estimator");

LearnedSwervePoseEstimator m_poseEstimator = new LearnedSwervePoseEstimator(
    m_kinematics,
    m_gyro.getRotation2d(),
    getModulePositions(),
    Pose2d.kZero,
    VecBuilder.fill(0.03, 0.03, Math.toRadians(1.5)),  // baseline floor
    VecBuilder.fill(0.25, 0.25, Math.toRadians(15.0)), // default AprilTag stdDevs
    modelDir
);

// 1. Periodic 50 Hz drivetrain update:
m_poseEstimator.getOdometry()
    .setMotorCurrents(driveCurrentsAmps, steerCurrentsAmps, vBusVolts)
    .setCommandedVelocities(targetModuleVelocities);
Pose2d pose = m_poseEstimator.updateWithTime(
    Timer.getTimestamp(), m_gyro.getRotation2d(), getModulePositions()
);

// 2. Fuse latency-compensated PhotonVision / Limelight MegaTag pose:
for (var est : photonPoseEstimator.update(camera.getAllUnreadResults())) {
    m_poseEstimator.addVisionMeasurement(
        est.estimatedPose.toPose2d(),
        est.timestampSeconds,
        visionStdDevsForTagDistance(est)
    );
}
```

---

## 5. Drop-In #3: CTRE Phoenix 6 `CommandSwerveDrivetrain` $\rightarrow$ `CtreLearnedSwerveOdometry`

Designed for **SystemCore CAN FD** (and CANivore) with `TalonFX` (Kraken X60 / X44 / Falcon 500), `CANcoder`, and `Pigeon2`.

### Automatically Configured CAN FD Signal Frequencies

When `attachTo(...)` or `createStandalone(...)` is called on a CAN FD bus, `CtreLearnedSwerveOdometry` configures all signals to match the Isaac Lab training environment:

| Device | Signals | CAN FD Rate | Classic CAN 2.0 Fallback |
|---|---|---|---|
| **Pigeon 2** (High-Rate Collector) | `AccelerationX`, `AccelerationY`, `AccelerationZ` | **1000 Hz** | 200 Hz |
| **Pigeon 2** (Orientation & Rates) | `Yaw`, `AngularVelocity{X,Y,Z}Device`, `GravityVector{X,Y,Z}` | **250 Hz** | 100 Hz |
| **Drive `TalonFX`** ($\times 4$) | `Position`, `Velocity`, `TorqueCurrent`, `SupplyVoltage` | **250 Hz** | 100 Hz |
| **Steer `TalonFX`** ($\times 4$) | `Position`, `Velocity`, `TorqueCurrent` | **250 Hz** | 100 Hz |
| **Azimuth `CANcoder`** ($\times 4$) | `Position` | **250 Hz** | 100 Hz |

A lock-free `CtreLearnedSwerve-1kHz` daemon thread runs `BaseStatusSignal.waitForAll(...)`, removes gravity (`Acceleration - GravityVector`), subtracts off-center IMU lever-arm kinematics ($\boldsymbol{\alpha}\times\mathbf{r}_{\text{imu}} + \boldsymbol{\omega}\times(\boldsymbol{\omega}\times\mathbf{r}_{\text{imu}})$), and accumulates $(\Delta v_x, \Delta v_y, a_{\text{peak}})$ in a double-banked ping-pong buffer with zero heap allocations.

### Mode B: 2-Line Live Attachment in Tuner X `CommandSwerveDrivetrain.java`

```java
// In CommandSwerveDrivetrain.java:
private final CtreLearnedSwerveOdometry m_learnedOdom;

// Inside constructor (after super(drivetrainConstants, modules)):
m_learnedOdom = CtreLearnedSwerveOdometry.attachTo(
    this,
    Filesystem.getDeployDirectory().toPath().resolve("swerve_estimator")
).setSyncAttachedDrivetrainPose(true);

// Inside periodic():
@Override
public void periodic() {
    Pose2d pose = m_learnedOdom.update(); // 50 Hz GRU step + syncs getState().Pose
}

// Vision fusion forwards to m_learnedOdom:
@Override
public void addVisionMeasurement(Pose2d visionPose, double timestampSeconds, Matrix<N3, N1> stdDevs) {
    m_learnedOdom.addVisionMeasurement(visionPose, timestampSeconds, stdDevs);
}
```

### Mode A: Standalone Replacement (Without Running CTRE's Internal Odometry Thread)

```java
CtreLearnedSwerveOdometry m_swerveOdom = CtreLearnedSwerveOdometry.createStandalone(
    Filesystem.getDeployDirectory().toPath().resolve("swerve_estimator"),
    TunerConstants.DrivetrainConstants,
    TunerConstants.FrontLeft,
    TunerConstants.FrontRight,
    TunerConstants.BackLeft,
    TunerConstants.BackRight
);

// Exposes CTRE's exact SwerveDriveState + learned uncertainty & slip fields:
CtreLearnedSwerveOdometry.LearnedSwerveState state = m_swerveOdom.getState();
Pose2d pose = state.Pose;
ChassisVelocities speeds = state.Velocities;
double[] velSigma = state.VelocityStdDevs;
boolean[] moduleSlipping = state.ModuleSlipping;
```
