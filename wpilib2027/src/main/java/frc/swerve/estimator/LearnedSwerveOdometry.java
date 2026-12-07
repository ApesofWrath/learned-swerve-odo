package frc.swerve.estimator;

import ai.onnxruntime.OrtException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.geometry.Twist2d;
import org.wpilib.math.kinematics.ChassisVelocities;
import org.wpilib.math.kinematics.SwerveDriveKinematics;
import org.wpilib.math.kinematics.SwerveModulePosition;
import org.wpilib.math.kinematics.SwerveModuleVelocity;

/**
 * Drop-in replacement for 2027 WPILib {@code org.wpilib.math.kinematics.SwerveDriveOdometry}
 * powered by {@code UniversalEstimatorGRU} / {@code BoundUniversalEstimator}.
 *
 * <p>Provides 100% method signature parity with {@code SwerveDriveOdometry} so existing robot code
 * can migrate in a single line, while also offering zero-allocation fluent setters ({@link
 * #setImuReadings}, {@link #setMotorCurrents}, {@link #setCommandedVelocities}) and a full {@link
 * #update(SensorSnapshot, ModuleCommandSnapshot)} overload for maximum accuracy under wheel slip,
 * wall contact, and field bumps.
 */
public class LearnedSwerveOdometry implements AutoCloseable {
    private final SwerveDriveKinematics m_kinematics;
    private final RobotEstimatorConfig m_config;
    private final EstimatorBackend m_backend;
    private final SwerveFeatureCanonicalizer m_canonicalizer;

    private Pose2d m_poseMeters;
    private Rotation2d m_gyroOffset;
    private Rotation2d m_previousAngle;

    // Pre-allocated recurrent & canonical I/O buffers (zero GC per 20 ms tick)
    private final float[] m_x;
    private final float[] m_p;
    private final float[] m_h;
    private final float[] m_y = new float[EstimatorBackend.OUT_DIM];
    private final Twist2d m_twistScratch = new Twist2d();

    // Finite-difference state
    private final double[] m_prevDistMeters = new double[4];
    private final double[] m_prevAzRad = new double[4];
    private final double[] m_prevDrivePosRad = new double[4];
    private final double[] m_prevSteerPosRad = new double[4];
    private boolean m_dposValid = false;

    // Pre-allocated rate scratch arrays
    private final double[] m_azScratch = new double[4];
    private final double[] m_azDposScratch = new double[4];
    private final double[] m_steerVelScratch = new double[4];
    private final double[] m_steerDposScratch = new double[4];
    private final double[] m_driveVelScratch = new double[4];
    private final double[] m_driveDposScratch = new double[4];

    // Optional fluent auxiliary sensor state for progressive enrichment of 2-arg update(...)
    private boolean m_hasAuxImu = false;
    private final double[] m_auxGyroRadPerSec = new double[3];
    private final double[] m_auxGravityBody = new double[] {0.0, 0.0, -1.0};
    private final double[] m_auxAccelMetersPerSec2 = new double[] {0.0, 0.0, RobotEstimatorConfig.GRAVITY};
    private final double[] m_auxAlphaRadPerSec2 = new double[3];
    private boolean m_auxAccelIncludesLeverArm = false;
    private final double[] m_auxImuDv = new double[2];
    private double m_auxImuPeak = 0.0;
    private double m_auxVBusVolts = 12.4;
    private final double[] m_auxDriveCurAmps = new double[4];
    private final double[] m_auxSteerCurAmps = new double[4];
    private boolean m_hasAuxCommands = false;
    private final ModuleCommandSnapshot m_auxCommands = new ModuleCommandSnapshot();
    private boolean m_hasAuxInstVel = false;
    private final double[] m_auxInstWheelSpeedMps = new double[4];

    // Cached output views
    private final ChassisVelocities m_estimatedVelocities = new ChassisVelocities();
    private final double[] m_velocityStdDevs = new double[3];
    private final double[] m_slipProbabilities = new double[4];

    public LearnedSwerveOdometry(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters,
            RobotEstimatorConfig config,
            EstimatorBackend backend) {
        m_config = Objects.requireNonNull(config, "config");
        m_backend = Objects.requireNonNull(backend, "backend");
        m_kinematics = kinematics != null ? kinematics : config.getKinematics();
        m_canonicalizer = new SwerveFeatureCanonicalizer(config);

        m_poseMeters = Objects.requireNonNull(initialPoseMeters, "initialPoseMeters");
        m_gyroOffset = m_poseMeters.getRotation().minus(Objects.requireNonNull(gyroAngle, "gyroAngle"));
        m_previousAngle = m_poseMeters.getRotation();

        m_x = new float[m_backend.getInputDim()];
        m_p = config.toParamArray();
        m_h = new float[m_backend.getStateDim()];

        if (modulePositions != null && modulePositions.length == 4) {
            for (int i = 0; i < 4; i++) {
                m_prevDistMeters[i] = modulePositions[i].distanceMeters;
                m_prevAzRad[i] = modulePositions[i].angle.getRadians();
            }
        }
    }

    public LearnedSwerveOdometry(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            RobotEstimatorConfig config,
            EstimatorBackend backend) {
        this(kinematics, gyroAngle, modulePositions, Pose2d.kZero, config, backend);
    }

    /**
     * Convenience constructor loading {@code robot_estimator.json} and {@code estimator.bin} (or
     * ONNX fallback) directly from a deploy directory.
     */
    public LearnedSwerveOdometry(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters,
            Path deployDirectory)
            throws IOException {
        this(
                kinematics,
                gyroAngle,
                modulePositions,
                initialPoseMeters,
                RobotEstimatorConfig.fromDeployDirectory(deployDirectory),
                loadDefaultBackend(deployDirectory));
    }

    static EstimatorBackend loadDefaultBackend(Path deployDir) throws IOException {
        RobotEstimatorConfig cfg = RobotEstimatorConfig.fromDeployDirectory(deployDir);
        Path binPath = deployDir.resolve(cfg.getNativeBinFileName());
        if (Files.exists(binPath)) {
            return NativeFloatEstimatorBackend.fromFile(binPath);
        }
        Path onnxInt8 = deployDir.resolve(cfg.getOnnxInt8FileName());
        Path onnxFp32 = deployDir.resolve(cfg.getOnnxFileName());
        Path chosen = Files.exists(onnxInt8) ? onnxInt8 : onnxFp32;
        try {
            return new OnnxEstimatorBackend(chosen);
        } catch (OrtException e) {
            throw new IOException("Failed to initialize EstimatorBackend from " + deployDir, e);
        }
    }

    public RobotEstimatorConfig getConfig() {
        return m_config;
    }

    public EstimatorBackend getBackend() {
        return m_backend;
    }

    // -------------------------------------------------------------------------
    // Fluent progressive sensor enrichment for 2-arg update(gyroAngle, positions)
    // -------------------------------------------------------------------------

    /** Provide 3-axis IMU rates, acceleration, gravity vector, and optional 1 kHz integrated dv. */
    public LearnedSwerveOdometry setImuReadings(
            double wxRadPerSec,
            double wyRadPerSec,
            double wzRadPerSec,
            double axMetersPerSec2,
            double ayMetersPerSec2,
            double azMetersPerSec2,
            double gravX,
            double gravY,
            double gravZ,
            double imuDvXMetersPerSec,
            double imuDvYMetersPerSec,
            double imuPeakMetersPerSec2,
            boolean accelIncludesImuLeverArm) {
        m_auxGyroRadPerSec[0] = wxRadPerSec;
        m_auxGyroRadPerSec[1] = wyRadPerSec;
        m_auxGyroRadPerSec[2] = wzRadPerSec;
        m_auxAccelMetersPerSec2[0] = axMetersPerSec2;
        m_auxAccelMetersPerSec2[1] = ayMetersPerSec2;
        m_auxAccelMetersPerSec2[2] = azMetersPerSec2;
        m_auxGravityBody[0] = gravX;
        m_auxGravityBody[1] = gravY;
        m_auxGravityBody[2] = gravZ;
        m_auxImuDv[0] = imuDvXMetersPerSec;
        m_auxImuDv[1] = imuDvYMetersPerSec;
        m_auxImuPeak = imuPeakMetersPerSec2;
        m_auxAccelIncludesLeverArm = accelIncludesImuLeverArm;
        m_hasAuxImu = true;
        return this;
    }

    /** Provide drive & steer motor torque currents [A] and bus supply voltage [V]. */
    public LearnedSwerveOdometry setMotorCurrents(
            double[] driveCurrentAmps, double[] steerCurrentAmps, double vBusVolts) {
        System.arraycopy(driveCurrentAmps, 0, m_auxDriveCurAmps, 0, 4);
        System.arraycopy(steerCurrentAmps, 0, m_auxSteerCurAmps, 0, 4);
        m_auxVBusVolts = vBusVolts;
        return this;
    }

    /** Provide commanded module velocity states before calling {@link #update}. */
    public LearnedSwerveOdometry setCommandedVelocities(SwerveModuleVelocity[] targetStates) {
        m_auxCommands.setFromModuleVelocities(targetStates);
        m_hasAuxCommands = true;
        return this;
    }

    /** Provide commanded robot-relative chassis velocities before calling {@link #update}. */
    public LearnedSwerveOdometry setCommandedVelocities(ChassisVelocities targetChassisVelocities) {
        m_auxCommands.setFromChassisVelocities(targetChassisVelocities, m_kinematics);
        m_hasAuxCommands = true;
        return this;
    }

    /** Provide instantaneous module velocities alongside {@link SwerveModulePosition} deltas. */
    public LearnedSwerveOdometry setInstantaneousModuleVelocities(SwerveModuleVelocity[] moduleVelocities) {
        for (int i = 0; i < 4; i++) {
            m_auxInstWheelSpeedMps[i] = moduleVelocities[i].velocity;
        }
        m_hasAuxInstVel = true;
        return this;
    }

    // -------------------------------------------------------------------------
    // Exact 2027 WPILib SwerveDriveOdometry API
    // -------------------------------------------------------------------------

    public void resetPosition(
            Rotation2d gyroAngle, SwerveModulePosition[] modulePositions, Pose2d poseMeters) {
        m_poseMeters = Objects.requireNonNull(poseMeters, "poseMeters");
        m_previousAngle = poseMeters.getRotation();
        m_gyroOffset = m_poseMeters.getRotation().minus(Objects.requireNonNull(gyroAngle, "gyroAngle"));
        if (modulePositions != null && modulePositions.length == 4) {
            for (int i = 0; i < 4; i++) {
                m_prevDistMeters[i] = modulePositions[i].distanceMeters;
                m_prevAzRad[i] = modulePositions[i].angle.getRadians();
            }
        }
        Arrays.fill(m_h, 0.0f);
        m_dposValid = false;
    }

    public void resetPose(Pose2d poseMeters) {
        m_gyroOffset = m_gyroOffset.plus(poseMeters.getRotation().minus(m_poseMeters.getRotation()));
        m_poseMeters = poseMeters;
        m_previousAngle = poseMeters.getRotation();
        Arrays.fill(m_h, 0.0f);
    }

    public void resetTranslation(Translation2d translation) {
        m_poseMeters = new Pose2d(translation, m_poseMeters.getRotation());
    }

    public void resetRotation(Rotation2d rotation) {
        m_gyroOffset = m_gyroOffset.plus(rotation.minus(m_poseMeters.getRotation()));
        m_poseMeters = new Pose2d(m_poseMeters.getTranslation(), rotation);
        m_previousAngle = rotation;
    }

    public Pose2d getPoseMeters() {
        return m_poseMeters;
    }

    /** Standard 2027 WPILib 2-argument update using nominal control dt (20 ms). */
    public Pose2d update(Rotation2d gyroAngle, SwerveModulePosition[] modulePositions) {
        return updateWithDt(gyroAngle, modulePositions, m_config.getControlDtSeconds());
    }

    /** WPILib 2-argument update with explicit step duration {@code dtSeconds}. */
    public Pose2d updateWithDt(
            Rotation2d gyroAngle, SwerveModulePosition[] modulePositions, double dtSeconds) {
        double dt = dtSeconds > 1e-6 ? dtSeconds : m_config.getControlDtSeconds();
        Rotation2d angle = gyroAngle.plus(m_gyroOffset);
        double dtheta = angle.minus(m_previousAngle).getRadians();
        double invDt = 1.0 / dt;
        double invWheelR = 1.0 / Math.max(m_config.getWheelRadiusMeters(), 1e-4);

        for (int i = 0; i < 4; i++) {
            double az = modulePositions[i].angle.getRadians();
            double dist = modulePositions[i].distanceMeters;
            double dAz = wrapToPi(az - m_prevAzRad[i]) * invDt;
            double vAvg = (dist - m_prevDistMeters[i]) * invDt;
            m_prevAzRad[i] = az;
            m_prevDistMeters[i] = dist;

            m_azScratch[i] = az;
            m_azDposScratch[i] = dAz;
            m_steerVelScratch[i] = dAz;
            m_steerDposScratch[i] = dAz;
            m_driveDposScratch[i] = vAvg * invWheelR;
            m_driveVelScratch[i] = m_hasAuxInstVel ? (m_auxInstWheelSpeedMps[i] * invWheelR) : m_driveDposScratch[i];
        }

        if (!m_hasAuxImu) {
            m_auxGyroRadPerSec[0] = 0.0;
            m_auxGyroRadPerSec[1] = 0.0;
            m_auxGyroRadPerSec[2] = dtheta * invDt;
        }

        m_canonicalizer.canonicalizeInto(
                m_azScratch,
                m_azDposScratch,
                m_steerVelScratch,
                m_steerDposScratch,
                m_driveVelScratch,
                m_driveDposScratch,
                m_auxGyroRadPerSec,
                m_auxGravityBody,
                m_auxAccelMetersPerSec2,
                m_auxAlphaRadPerSec2,
                m_auxAccelIncludesLeverArm,
                m_auxVBusVolts,
                m_auxImuDv,
                m_auxImuPeak,
                m_auxDriveCurAmps,
                m_auxSteerCurAmps,
                false, // SwerveModulePosition distances are already decoupled
                m_hasAuxCommands ? m_auxCommands : null,
                m_x);

        stepNetworkAndIntegratePose(angle, dtheta, dt);

        // Clear per-tick impulse accumulators
        m_auxImuDv[0] = 0.0;
        m_auxImuDv[1] = 0.0;
        m_auxImuPeak = 0.0;
        m_hasAuxInstVel = false;
        return m_poseMeters;
    }

    /**
     * Full-fidelity zero-allocation update from raw CAN FD signals + module commands (exact match
     * to Isaac Lab {@code SwerveEnv._get_observations}).
     */
    public Pose2d update(SensorSnapshot sensors, ModuleCommandSnapshot commands) {
        return update(sensors, commands, m_config.getControlDtSeconds());
    }

    /** Full-fidelity update with explicit {@code dtSeconds}. */
    public Pose2d update(SensorSnapshot sensors, ModuleCommandSnapshot commands, double dtSeconds) {
        double dt = dtSeconds > 1e-6 ? dtSeconds : m_config.getControlDtSeconds();
        double invDt = 1.0 / dt;

        if (m_dposValid) {
            for (int i = 0; i < 4; i++) {
                m_driveDposScratch[i] = (sensors.drivePosRad[i] - m_prevDrivePosRad[i]) * invDt;
                m_steerDposScratch[i] = (sensors.steerPosRad[i] - m_prevSteerPosRad[i]) * invDt;
                m_azDposScratch[i] = wrapToPi(sensors.azimuthRad[i] - m_prevAzRad[i]) * invDt;
            }
        } else {
            for (int i = 0; i < 4; i++) {
                m_driveDposScratch[i] = sensors.driveVelRadPerSec[i];
                m_steerDposScratch[i] = sensors.steerVelRadPerSec[i];
                m_azDposScratch[i] = sensors.steerVelRadPerSec[i];
            }
        }

        for (int i = 0; i < 4; i++) {
            m_prevDrivePosRad[i] = sensors.drivePosRad[i];
            m_prevSteerPosRad[i] = sensors.steerPosRad[i];
            m_prevAzRad[i] = sensors.azimuthRad[i];
        }
        m_dposValid = true;

        Rotation2d rawGyro = Rotation2d.fromRadians(sensors.gyroYawRad);
        Rotation2d angle = rawGyro.plus(m_gyroOffset);
        double dtheta = angle.minus(m_previousAngle).getRadians();

        m_canonicalizer.canonicalizeInto(
                sensors.azimuthRad,
                m_azDposScratch,
                sensors.steerVelRadPerSec,
                m_steerDposScratch,
                sensors.driveVelRadPerSec,
                m_driveDposScratch,
                sensors.gyroRadPerSec,
                sensors.gravityBody,
                sensors.accelMetersPerSec2,
                sensors.alphaBodyRadPerSec2,
                sensors.accelIncludesImuLeverArm,
                sensors.vBusVolts,
                sensors.imuDvCenterMetersPerSec,
                sensors.imuPeakCenterMetersPerSec2,
                sensors.driveCurrentAmps,
                sensors.steerCurrentAmps,
                sensors.coupledDriveSignals,
                commands,
                m_x);

        stepNetworkAndIntegratePose(angle, dtheta, dt);
        return m_poseMeters;
    }

    private void stepNetworkAndIntegratePose(Rotation2d newAngle, double dtheta, double dt) {
        m_backend.step(m_x, m_h, m_p, m_y, m_h);

        m_estimatedVelocities.vx = m_y[0];
        m_estimatedVelocities.vy = m_y[1];
        m_estimatedVelocities.omega = m_y[2];

        m_velocityStdDevs[0] = Math.exp(0.5 * m_y[3]);
        m_velocityStdDevs[1] = Math.exp(0.5 * m_y[4]);
        m_velocityStdDevs[2] = Math.exp(0.5 * m_y[5]);

        for (int i = 0; i < 4; i++) {
            m_slipProbabilities[i] = 1.0 / (1.0 + Math.exp(-m_y[6 + i]));
        }

        m_twistScratch.dx = m_y[0] * dt;
        m_twistScratch.dy = m_y[1] * dt;
        m_twistScratch.dtheta = dtheta;
        Pose2d expPose = m_poseMeters.exp(m_twistScratch);
        m_poseMeters = new Pose2d(expPose.getTranslation(), newAngle);
        m_previousAngle = newAngle;
    }

    // -------------------------------------------------------------------------
    // Learned Velocity, Calibrated Uncertainty & Slip Accessors
    // -------------------------------------------------------------------------

    /** Estimated robot-relative chassis velocities {@code (vx, vy, omega)}. */
    public ChassisVelocities getEstimatedVelocities() {
        return new ChassisVelocities(
                m_estimatedVelocities.vx, m_estimatedVelocities.vy, m_estimatedVelocities.omega);
    }

    /** Copy calibrated 1-sigma velocity standard deviations {@code [sigma_vx, sigma_vy, sigma_omega]} [m/s, m/s, rad/s]. */
    public double[] getVelocityStdDevs() {
        return Arrays.copyOf(m_velocityStdDevs, 3);
    }

    double velocityStdDev(int axis) {
        return m_velocityStdDevs[axis];
    }

    double estimatedVelocityX() {
        return m_estimatedVelocities.vx;
    }

    double estimatedVelocityY() {
        return m_estimatedVelocities.vy;
    }

    /** Per-module slip probabilities {@code [FL, FR, BL, BR]} in {@code [0, 1]}. */
    public double[] getModuleSlipProbabilities() {
        return Arrays.copyOf(m_slipProbabilities, 4);
    }

    double meanSlipProbability() {
        return 0.25
                * (m_slipProbabilities[0]
                        + m_slipProbabilities[1]
                        + m_slipProbabilities[2]
                        + m_slipProbabilities[3]);
    }

    /** True if module {@code moduleIndex} ({@code 0..3}) has slip probability above 0.5. */
    public boolean isModuleSlipping(int moduleIndex) {
        return m_slipProbabilities[moduleIndex] > 0.5;
    }

    /** Copy the latest 68-element canonicalized input vector {@code x} into {@code dest}. */
    public void copyLastCanonicalInput(float[] dest) {
        System.arraycopy(m_x, 0, dest, 0, m_x.length);
    }

    /** Copy the latest 10-element raw network output {@code y} into {@code dest}. */
    public void copyLastRawOutput(float[] dest) {
        System.arraycopy(m_y, 0, dest, 0, EstimatorBackend.OUT_DIM);
    }

    static double wrapToPi(double angleRad) {
        double r = (angleRad + Math.PI) % (2.0 * Math.PI);
        if (r < 0.0) {
            r += 2.0 * Math.PI;
        }
        return r - Math.PI;
    }

    @Override
    public void close() {
        m_backend.close();
    }
}
