package frc.swerve.estimator;

import com.ctre.phoenix6.BaseStatusSignal;
import com.ctre.phoenix6.CANBus;
import com.ctre.phoenix6.StatusSignal;
import com.ctre.phoenix6.hardware.CANcoder;
import com.ctre.phoenix6.hardware.Pigeon2;
import com.ctre.phoenix6.hardware.TalonFX;
import com.ctre.phoenix6.swerve.SwerveDrivetrain;
import com.ctre.phoenix6.swerve.SwerveDrivetrainConstants;
import com.ctre.phoenix6.swerve.SwerveModule;
import com.ctre.phoenix6.swerve.SwerveModuleConstants;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import org.wpilib.math.Matrix;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation3d;
import org.wpilib.math.kinematics.ChassisVelocities;
import org.wpilib.math.kinematics.SwerveModulePosition;
import org.wpilib.math.kinematics.SwerveModuleVelocity;
import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N3;
import org.wpilib.system.Timer;

/**
 * CTRE Phoenix 6 drop-in odometry & pose estimator for SystemCore CAN FD.
 *
 * <p>Supports **both** integration modes:
 *
 * <ol>
 *   <li><b>Live 2-line attachment</b> ({@link #attachTo(SwerveDrivetrain, Path)}) onto an existing
 *       Phoenix Tuner X {@code SwerveDrivetrain} / {@code CommandSwerveDrivetrain}, automatically
 *       wiring its {@code TalonFX}, {@code CANcoder}, {@code Pigeon2}, and target module states.
 *   <li><b>Standalone replacement</b> ({@link #createStandalone}) exposing CTRE's exact {@link
 *       #getState()}, {@link #resetPose(Pose2d)}, {@link #seedFieldCentric()}, {@link
 *       #addVisionMeasurement}, {@link #samplePoseAt(double)}, and {@link #registerTelemetry} API.
 * </ol>
 *
 * <p>Includes a lock-free **1 kHz Pigeon 2 linear acceleration integrator** (using a double-banked
 * ping-pong accumulator so neither the 1 kHz collector nor the 50 Hz estimator ever blocks or
 * allocates) and configures **250 Hz CAN FD** feedback signals matching the Isaac Lab simulation.
 */
public final class CtreLearnedSwerveOdometry implements AutoCloseable {
    private static final double TWO_PI = 2.0 * Math.PI;
    private static final double DEG_TO_RAD = Math.PI / 180.0;

    /**
     * Extended {@link SwerveDrivetrain.SwerveDriveState} carrying GRU-calibrated velocity std-devs,
     * per-module slip probabilities, and the 3x3 field pose error covariance.
     */
    public static final class LearnedSwerveState extends SwerveDrivetrain.SwerveDriveState {
        public double[] VelocityStdDevs = new double[3];
        public double[] ModuleSlipProbabilities = new double[4];
        public boolean[] ModuleSlipping = new boolean[4];
        public Matrix<N3, N3> PoseCovariance = new Matrix<>(N3.instance, N3.instance);

        @Override
        public LearnedSwerveState clone() {
            LearnedSwerveState c = new LearnedSwerveState();
            c.Pose = Pose;
            c.Velocities = new ChassisVelocities(Velocities.vx, Velocities.vy, Velocities.omega);
            c.ModuleStates = Arrays.copyOf(ModuleStates, ModuleStates.length);
            c.ModuleTargets = Arrays.copyOf(ModuleTargets, ModuleTargets.length);
            c.ModulePositions = Arrays.copyOf(ModulePositions, ModulePositions.length);
            c.RawHeading = RawHeading;
            c.Timestamp = Timestamp;
            c.OdometryPeriod = OdometryPeriod;
            c.SuccessfulDaqs = SuccessfulDaqs;
            c.FailedDaqs = FailedDaqs;
            c.VelocityStdDevs = Arrays.copyOf(VelocityStdDevs, 3);
            c.ModuleSlipProbabilities = Arrays.copyOf(ModuleSlipProbabilities, 4);
            c.ModuleSlipping = Arrays.copyOf(ModuleSlipping, 4);
            c.PoseCovariance = PoseCovariance;
            return c;
        }
    }

    private final RobotEstimatorConfig m_config;
    private final LearnedSwervePoseEstimator m_poseEstimator;
    private final SwerveDrivetrain<?, ?, ?> m_attachedDrivetrain;
    private final Pigeon2 m_pigeon;
    private final TalonFX[] m_driveMotors = new TalonFX[4];
    private final TalonFX[] m_steerMotors = new TalonFX[4];
    private final CANcoder[] m_encoders = new CANcoder[4];

    // Cached StatusSignals
    private final StatusSignal<?> m_sigYaw;
    private final StatusSignal<?> m_sigWx;
    private final StatusSignal<?> m_sigWy;
    private final StatusSignal<?> m_sigWz;
    private final StatusSignal<?> m_sigGx;
    private final StatusSignal<?> m_sigGy;
    private final StatusSignal<?> m_sigGz;
    private final StatusSignal<?> m_sigAx;
    private final StatusSignal<?> m_sigAy;
    private final StatusSignal<?> m_sigAz;
    private final BaseStatusSignal[] m_highRateImuSignals;
    private final BaseStatusSignal[] m_odomSignals;

    private final StatusSignal<?>[] m_sigDrivePos = new StatusSignal<?>[4];
    private final StatusSignal<?>[] m_sigDriveVel = new StatusSignal<?>[4];
    private final StatusSignal<?>[] m_sigDriveCur = new StatusSignal<?>[4];
    private final StatusSignal<?>[] m_sigSteerPos = new StatusSignal<?>[4];
    private final StatusSignal<?>[] m_sigSteerVel = new StatusSignal<?>[4];
    private final StatusSignal<?>[] m_sigSteerCur = new StatusSignal<?>[4];
    private final StatusSignal<?>[] m_sigCancoderPos = new StatusSignal<?>[4];
    private final StatusSignal<?> m_sigSupplyVoltage;

    // Lock-free ping-pong 1 kHz IMU accumulator (2 banks so 1 kHz writer and 50 Hz reader never contend)
    private static final class ImuBank {
        double dvX = 0.0;
        double dvY = 0.0;
        double peakXY = 0.0;
        int samples = 0;
    }

    private final ImuBank[] m_imuBanks = new ImuBank[] {new ImuBank(), new ImuBank()};
    private final AtomicInteger m_activeBank = new AtomicInteger(0);

    // 1 kHz lever-arm angular acceleration filter state (owned by 1 kHz collector / deterministic caller)
    private final double m_imuRx;
    private final double m_imuRy;
    private final double m_imuRz;
    private boolean m_imuHasPrevW = false;
    private double m_prevWx = 0.0;
    private double m_prevWy = 0.0;
    private double m_prevWz = 0.0;
    private final double[] m_alphaLp = new double[3];
    private final double[] m_leverScratch = new double[3];

    // Background 1 kHz thread management
    private final AtomicBoolean m_running = new AtomicBoolean(false);
    private Thread m_collectorThread = null;
    private int m_successfulDaqs = 0;
    private int m_failedDaqs = 0;

    // Zero-allocation 50 Hz working snapshots & published state
    private final SensorSnapshot m_sensorSnapshot = new SensorSnapshot();
    private final ModuleCommandSnapshot m_commandSnapshot = new ModuleCommandSnapshot();
    private final SwerveModuleVelocity[] m_manualTargets = new SwerveModuleVelocity[] {
        new SwerveModuleVelocity(),
        new SwerveModuleVelocity(),
        new SwerveModuleVelocity(),
        new SwerveModuleVelocity()
    };
    private boolean m_hasManualTargets = false;
    private boolean m_syncAttachedDrivetrainPose = false;
    private Rotation2d m_operatorForwardDirection = Rotation2d.kZero;
    private volatile LearnedSwerveState m_publishedState = new LearnedSwerveState();
    private volatile Consumer<LearnedSwerveState> m_telemetryConsumer = null;

    public CtreLearnedSwerveOdometry(
            RobotEstimatorConfig config,
            EstimatorBackend backend,
            Pigeon2 pigeon,
            TalonFX[] driveMotors,
            TalonFX[] steerMotors,
            CANcoder[] encoders,
            SwerveDrivetrain<?, ?, ?> attachedDrivetrain,
            boolean isCanFd,
            boolean autoStartThread) {
        m_config = Objects.requireNonNull(config, "config");
        m_pigeon = Objects.requireNonNull(pigeon, "pigeon");
        m_attachedDrivetrain = attachedDrivetrain;
        System.arraycopy(driveMotors, 0, m_driveMotors, 0, 4);
        System.arraycopy(steerMotors, 0, m_steerMotors, 0, 4);
        System.arraycopy(encoders, 0, m_encoders, 0, 4);

        Translation3d imuOff = config.getImuOffsetMeters();
        m_imuRx = imuOff.getX();
        m_imuRy = imuOff.getY();
        m_imuRz = imuOff.getZ();

        SwerveModulePosition[] initPositions = new SwerveModulePosition[] {
            new SwerveModulePosition(),
            new SwerveModulePosition(),
            new SwerveModulePosition(),
            new SwerveModulePosition()
        };
        m_poseEstimator = new LearnedSwervePoseEstimator(
                config.getKinematics(),
                Rotation2d.kZero,
                initPositions,
                Pose2d.kZero,
                config,
                backend);

        m_sigYaw = m_pigeon.getYaw();
        m_sigWx = m_pigeon.getAngularVelocityXDevice();
        m_sigWy = m_pigeon.getAngularVelocityYDevice();
        m_sigWz = m_pigeon.getAngularVelocityZDevice();
        m_sigGx = m_pigeon.getGravityVectorX();
        m_sigGy = m_pigeon.getGravityVectorY();
        m_sigGz = m_pigeon.getGravityVectorZ();
        m_sigAx = m_pigeon.getAccelerationX();
        m_sigAy = m_pigeon.getAccelerationY();
        m_sigAz = m_pigeon.getAccelerationZ();

        for (int i = 0; i < 4; i++) {
            m_sigDrivePos[i] = m_driveMotors[i].getPosition();
            m_sigDriveVel[i] = m_driveMotors[i].getVelocity();
            m_sigDriveCur[i] = m_driveMotors[i].getTorqueCurrent();
            m_sigSteerPos[i] = m_steerMotors[i].getPosition();
            m_sigSteerVel[i] = m_steerMotors[i].getVelocity();
            m_sigSteerCur[i] = m_steerMotors[i].getTorqueCurrent();
            m_sigCancoderPos[i] = m_encoders[i].getPosition();
        }
        m_sigSupplyVoltage = m_driveMotors[0].getSupplyVoltage();

        m_highRateImuSignals = new BaseStatusSignal[] {
            m_sigAx, m_sigAy, m_sigAz, m_sigGx, m_sigGy, m_sigGz, m_sigWx, m_sigWy, m_sigWz
        };

        m_odomSignals = new BaseStatusSignal[30];
        int k = 0;
        m_odomSignals[k++] = m_sigYaw;
        m_odomSignals[k++] = m_sigSupplyVoltage;
        for (int i = 0; i < 4; i++) {
            m_odomSignals[k++] = m_sigDrivePos[i];
            m_odomSignals[k++] = m_sigDriveVel[i];
            m_odomSignals[k++] = m_sigDriveCur[i];
            m_odomSignals[k++] = m_sigSteerPos[i];
            m_odomSignals[k++] = m_sigSteerVel[i];
            m_odomSignals[k++] = m_sigSteerCur[i];
            m_odomSignals[k++] = m_sigCancoderPos[i];
        }

        configureSignalFrequencies(isCanFd);
        if (autoStartThread) {
            startCollectorThread();
        }
    }

    // -------------------------------------------------------------------------
    // Factory Methods (Mode A: Standalone, Mode B: Live Tuner X Attachment)
    // -------------------------------------------------------------------------

    /**
     * Mode B: Attach directly to an existing Phoenix Tuner X {@link SwerveDrivetrain} / {@code
     * CommandSwerveDrivetrain} in 2 lines of code.
     */
    public static CtreLearnedSwerveOdometry attachTo(
            SwerveDrivetrain<?, ?, ?> drivetrain, Path deployDirectory) throws IOException {
        return attachTo(drivetrain, deployDirectory, true);
    }

    public static CtreLearnedSwerveOdometry attachTo(
            SwerveDrivetrain<?, ?, ?> drivetrain, Path deployDirectory, boolean autoStartCollector)
            throws IOException {
        RobotEstimatorConfig cfg = RobotEstimatorConfig.fromDeployDirectory(deployDirectory);
        EstimatorBackend backend = LearnedSwerveOdometry.loadDefaultBackend(deployDirectory);
        return attachTo(drivetrain, cfg, backend, autoStartCollector);
    }

    public static CtreLearnedSwerveOdometry attachTo(
            SwerveDrivetrain<?, ?, ?> drivetrain,
            RobotEstimatorConfig config,
            EstimatorBackend backend,
            boolean autoStartCollector) {
        TalonFX[] driveMotors = new TalonFX[4];
        TalonFX[] steerMotors = new TalonFX[4];
        CANcoder[] encoders = new CANcoder[4];
        for (int i = 0; i < 4; i++) {
            SwerveModule<?, ?, ?> mod = drivetrain.getModule(i);
            if (!(mod.getDriveMotor() instanceof TalonFX dm)
                    || !(mod.getSteerMotor() instanceof TalonFX sm)
                    || !(mod.getEncoder() instanceof CANcoder cc)) {
                throw new IllegalArgumentException(
                        "attachTo requires TalonFX drive/steer motors and CANcoder azimuth encoders");
            }
            driveMotors[i] = dm;
            steerMotors[i] = sm;
            encoders[i] = cc;
        }
        boolean isFd = drivetrain.getCANBus().isNetworkFD();
        return new CtreLearnedSwerveOdometry(
                config,
                backend,
                drivetrain.getPigeon2(),
                driveMotors,
                steerMotors,
                encoders,
                drivetrain,
                isFd,
                autoStartCollector);
    }

    /**
     * Mode A: Create a standalone CTRE CAN FD swerve estimator directly from {@link
     * SwerveDrivetrainConstants}, {@link SwerveModuleConstants}, and an exported deploy bundle.
     */
    public static CtreLearnedSwerveOdometry createStandalone(
            Path deployDirectory,
            SwerveDrivetrainConstants drivetrainConstants,
            SwerveModuleConstants<?, ?, ?>... modules)
            throws IOException {
        return createStandalone(deployDirectory, true, drivetrainConstants, modules);
    }

    public static CtreLearnedSwerveOdometry createStandalone(
            Path deployDirectory,
            boolean autoStartCollector,
            SwerveDrivetrainConstants drivetrainConstants,
            SwerveModuleConstants<?, ?, ?>... modules)
            throws IOException {
        if (modules.length != 4) {
            throw new IllegalArgumentException("Expected 4 SwerveModuleConstants");
        }
        RobotEstimatorConfig cfg = RobotEstimatorConfig.fromDeployDirectory(deployDirectory);
        EstimatorBackend backend = LearnedSwerveOdometry.loadDefaultBackend(deployDirectory);
        CANBus bus = new CANBus(drivetrainConstants.CANBusName);
        Pigeon2 pigeon = new Pigeon2(drivetrainConstants.Pigeon2Id, bus);
        TalonFX[] dms = new TalonFX[4];
        TalonFX[] sms = new TalonFX[4];
        CANcoder[] ccs = new CANcoder[4];
        for (int i = 0; i < 4; i++) {
            dms[i] = new TalonFX(modules[i].DriveMotorId, bus);
            sms[i] = new TalonFX(modules[i].SteerMotorId, bus);
            ccs[i] = new CANcoder(modules[i].EncoderId, bus);
        }
        return new CtreLearnedSwerveOdometry(
                cfg, backend, pigeon, dms, sms, ccs, null, bus.isNetworkFD(), autoStartCollector);
    }

    /** Configure Pigeon 2 (1 kHz accel, 250 Hz gyro) and TalonFX / CANcoder (250 Hz) update rates. */
    public final void configureSignalFrequencies(boolean canFd) {
        double imuHz = canFd ? 1000.0 : 200.0;
        double odomHz = canFd ? 250.0 : 100.0;
        BaseStatusSignal.setUpdateFrequencyForAll(imuHz, m_sigAx, m_sigAy, m_sigAz);
        BaseStatusSignal.setUpdateFrequencyForAll(
                odomHz, m_sigWx, m_sigWy, m_sigWz, m_sigGx, m_sigGy, m_sigGz);
        BaseStatusSignal.setUpdateFrequencyForAll(odomHz, m_odomSignals);
    }

    /** Enable/disable automatic syncing of {@code drivetrain.resetPose(learnedPose)} in Mode B. */
    public CtreLearnedSwerveOdometry setSyncAttachedDrivetrainPose(boolean enable) {
        m_syncAttachedDrivetrainPose = enable;
        return this;
    }

    /** Set commanded module states when running in standalone Mode A without an attached drivetrain. */
    public void setCommandedModuleStates(SwerveModuleVelocity[] targetStates) {
        for (int i = 0; i < 4; i++) {
            m_manualTargets[i] = targetStates[i];
        }
        m_hasManualTargets = true;
    }

    // -------------------------------------------------------------------------
    // Lock-Free 1 kHz IMU Collector Thread
    // -------------------------------------------------------------------------

    public synchronized void startCollectorThread() {
        if (m_running.get()) {
            return;
        }
        m_running.set(true);
        m_collectorThread = new Thread(this::collectorLoop, "CtreLearnedSwerve-1kHz");
        m_collectorThread.setDaemon(true);
        m_collectorThread.setPriority(Thread.MAX_PRIORITY);
        m_collectorThread.start();
    }

    public synchronized void stopCollectorThread() {
        m_running.set(false);
        if (m_collectorThread != null) {
            m_collectorThread.interrupt();
            try {
                m_collectorThread.join(100);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            m_collectorThread = null;
        }
    }

    private void collectorLoop() {
        double prevTime = Timer.getTimestamp();
        while (m_running.get()) {
            var status = BaseStatusSignal.waitForAll(0.002, m_highRateImuSignals);
            double now = Timer.getTimestamp();
            double dt = Math.max(2e-4, Math.min(now - prevTime, 0.02));
            prevTime = now;
            if (status.isOK()) {
                m_successfulDaqs++;
                ingestImuSample1kHz(
                        m_sigAx.getValueAsDouble(),
                        m_sigAy.getValueAsDouble(),
                        m_sigAz.getValueAsDouble(),
                        m_sigGx.getValueAsDouble(),
                        m_sigGy.getValueAsDouble(),
                        m_sigGz.getValueAsDouble(),
                        m_sigWx.getValueAsDouble(),
                        m_sigWy.getValueAsDouble(),
                        m_sigWz.getValueAsDouble(),
                        dt);
            } else {
                m_failedDaqs++;
            }
        }
    }

    /**
     * Ingest one high-rate Pigeon 2 sample into the active ping-pong accumulator bank. Public so
     * deterministic simulation / unit tests can drive exact 1 kHz substeps without thread jitter.
     */
    public void ingestImuSample1kHz(
            double accelXg,
            double accelYg,
            double accelZg,
            double gravVecXg,
            double gravVecYg,
            double gravVecZg,
            double wxDegPerSec,
            double wyDegPerSec,
            double wzDegPerSec,
            double dtSeconds) {
        double dt = Math.max(dtSeconds, 1e-5);
        double wx = wxDegPerSec * DEG_TO_RAD;
        double wy = wyDegPerSec * DEG_TO_RAD;
        double wz = wzDegPerSec * DEG_TO_RAD;

        if (m_imuHasPrevW) {
            m_alphaLp[0] += 0.2 * (((wx - m_prevWx) / dt) - m_alphaLp[0]);
            m_alphaLp[1] += 0.2 * (((wy - m_prevWy) / dt) - m_alphaLp[1]);
            m_alphaLp[2] += 0.2 * (((wz - m_prevWz) / dt) - m_alphaLp[2]);
        }
        m_prevWx = wx;
        m_prevWy = wy;
        m_prevWz = wz;
        m_imuHasPrevW = true;

        // Gravity-removed linear acceleration at IMU mount [m/s^2]
        double linImuX = (accelXg - gravVecXg) * RobotEstimatorConfig.GRAVITY;
        double linImuY = (accelYg - gravVecYg) * RobotEstimatorConfig.GRAVITY;
        double linImuZ = (accelZg - gravVecZg) * RobotEstimatorConfig.GRAVITY;

        SwerveFeatureCanonicalizer.computeLeverArmAccel(
                wx, wy, wz, m_alphaLp[0], m_alphaLp[1], m_alphaLp[2], m_imuRx, m_imuRy, m_imuRz, m_leverScratch);

        double aCenterX = linImuX - m_leverScratch[0];
        double aCenterY = linImuY - m_leverScratch[1];
        double horizMag = Math.hypot(aCenterX, aCenterY);

        ImuBank bank = m_imuBanks[m_activeBank.get()];
        bank.dvX += aCenterX * dt;
        bank.dvY += aCenterY * dt;
        if (horizMag > bank.peakXY) {
            bank.peakXY = horizMag;
        }
        bank.samples++;
    }

    // -------------------------------------------------------------------------
    // 50 Hz Periodic Update & CTRE SwerveDrivetrain API Surface
    // -------------------------------------------------------------------------

    /** Execute a 50 Hz odometry & pose-estimation tick using {@code Timer.getTimestamp()}. */
    public Pose2d update() {
        return updateWithTime(Timer.getTimestamp());
    }

    /** Execute a 50 Hz odometry & pose-estimation tick at {@code currentTimeSeconds}. */
    public Pose2d updateWithTime(double currentTimeSeconds) {
        BaseStatusSignal.refreshAll(m_odomSignals);
        BaseStatusSignal.refreshAll(m_highRateImuSignals);

        // Swap ping-pong bank atomically so the 1 kHz collector continues uninterrupted
        int curBankIdx = m_activeBank.get();
        int prevBankIdx = m_activeBank.getAndSet(1 - curBankIdx);
        ImuBank drained = m_imuBanks[prevBankIdx];
        double dvX = drained.dvX;
        double dvY = drained.dvY;
        double peakXY = drained.peakXY;
        drained.dvX = 0.0;
        drained.dvY = 0.0;
        drained.peakXY = 0.0;
        drained.samples = 0;

        double yawRad = m_sigYaw.getValueAsDouble() * DEG_TO_RAD;
        m_sensorSnapshot.gyroYawRad = yawRad;
        m_sensorSnapshot.gyroRadPerSec[0] = m_sigWx.getValueAsDouble() * DEG_TO_RAD;
        m_sensorSnapshot.gyroRadPerSec[1] = m_sigWy.getValueAsDouble() * DEG_TO_RAD;
        m_sensorSnapshot.gyroRadPerSec[2] = m_sigWz.getValueAsDouble() * DEG_TO_RAD;

        // Pigeon 2 GravityVector is +1g upright; canonical projected_gravity_b is -1 upright
        double gx = -m_sigGx.getValueAsDouble();
        double gy = -m_sigGy.getValueAsDouble();
        double gz = -m_sigGz.getValueAsDouble();
        double gNorm = Math.sqrt(gx * gx + gy * gy + gz * gz);
        if (gNorm > 1e-3) {
            m_sensorSnapshot.gravityBody[0] = gx / gNorm;
            m_sensorSnapshot.gravityBody[1] = gy / gNorm;
            m_sensorSnapshot.gravityBody[2] = gz / gNorm;
        } else {
            m_sensorSnapshot.gravityBody[0] = 0.0;
            m_sensorSnapshot.gravityBody[1] = 0.0;
            m_sensorSnapshot.gravityBody[2] = -1.0;
        }

        m_sensorSnapshot.accelMetersPerSec2[0] = m_sigAx.getValueAsDouble() * RobotEstimatorConfig.GRAVITY;
        m_sensorSnapshot.accelMetersPerSec2[1] = m_sigAy.getValueAsDouble() * RobotEstimatorConfig.GRAVITY;
        m_sensorSnapshot.accelMetersPerSec2[2] = m_sigAz.getValueAsDouble() * RobotEstimatorConfig.GRAVITY;
        m_sensorSnapshot.alphaBodyRadPerSec2[0] = m_alphaLp[0];
        m_sensorSnapshot.alphaBodyRadPerSec2[1] = m_alphaLp[1];
        m_sensorSnapshot.alphaBodyRadPerSec2[2] = m_alphaLp[2];
        m_sensorSnapshot.accelIncludesImuLeverArm = true;
        m_sensorSnapshot.vBusVolts = m_sigSupplyVoltage.getValueAsDouble();
        m_sensorSnapshot.imuDvCenterMetersPerSec[0] = dvX;
        m_sensorSnapshot.imuDvCenterMetersPerSec[1] = dvY;
        m_sensorSnapshot.imuPeakCenterMetersPerSec2 = peakXY;
        m_sensorSnapshot.coupledDriveSignals = true;

        double invDriveRatio = TWO_PI / m_config.getDriveRatio();
        double invSteerRatio = TWO_PI / m_config.getSteerRatio();
        double cr = m_config.getCoupleOverRatio();
        double wheelR = m_config.getWheelRadiusMeters();

        LearnedSwerveState nextState = new LearnedSwerveState();
        for (int i = 0; i < 4; i++) {
            double azRad = LearnedSwerveOdometry.wrapToPi(m_sigCancoderPos[i].getValueAsDouble() * TWO_PI);
            double drivePosRad = m_sigDrivePos[i].getValueAsDouble() * invDriveRatio;
            double driveVelRadS = m_sigDriveVel[i].getValueAsDouble() * invDriveRatio;
            double steerPosRad = m_sigSteerPos[i].getValueAsDouble() * invSteerRatio;
            double steerVelRadS = m_sigSteerVel[i].getValueAsDouble() * invSteerRatio;

            m_sensorSnapshot.azimuthRad[i] = azRad;
            m_sensorSnapshot.drivePosRad[i] = drivePosRad;
            m_sensorSnapshot.driveVelRadPerSec[i] = driveVelRadS;
            m_sensorSnapshot.steerPosRad[i] = steerPosRad;
            m_sensorSnapshot.steerVelRadPerSec[i] = steerVelRadS;
            m_sensorSnapshot.driveCurrentAmps[i] = m_sigDriveCur[i].getValueAsDouble();
            m_sensorSnapshot.steerCurrentAmps[i] = m_sigSteerCur[i].getValueAsDouble();

            Rotation2d modAngle = Rotation2d.fromRadians(azRad);
            double decoupledDistM = (drivePosRad - cr * steerPosRad) * wheelR;
            double decoupledSpeedMps = (driveVelRadS - cr * steerVelRadS) * wheelR;
            nextState.ModulePositions[i] = new SwerveModulePosition(decoupledDistM, modAngle);
            nextState.ModuleStates[i] = new SwerveModuleVelocity(decoupledSpeedMps, modAngle);
        }

        ModuleCommandSnapshot cmds = null;
        if (m_attachedDrivetrain != null) {
            for (int i = 0; i < 4; i++) {
                SwerveModuleVelocity tgt = m_attachedDrivetrain.getModule(i).getTargetState();
                nextState.ModuleTargets[i] = tgt;
                m_manualTargets[i] = tgt;
            }
            cmds = m_commandSnapshot.setFromModuleVelocities(m_manualTargets);
        } else if (m_hasManualTargets) {
            for (int i = 0; i < 4; i++) {
                nextState.ModuleTargets[i] = m_manualTargets[i];
            }
            cmds = m_commandSnapshot.setFromModuleVelocities(m_manualTargets);
        }

        Pose2d estimatedPose = m_poseEstimator.updateWithTime(currentTimeSeconds, m_sensorSnapshot, cmds);

        nextState.Pose = estimatedPose;
        nextState.Velocities = m_poseEstimator.getEstimatedVelocities();
        nextState.RawHeading = Rotation2d.fromRadians(yawRad);
        nextState.Timestamp = currentTimeSeconds;
        nextState.OdometryPeriod = m_config.getControlDtSeconds();
        nextState.SuccessfulDaqs = m_successfulDaqs;
        nextState.FailedDaqs = m_failedDaqs;
        nextState.VelocityStdDevs = m_poseEstimator.getVelocityStdDevs();
        nextState.ModuleSlipProbabilities = m_poseEstimator.getModuleSlipProbabilities();
        for (int i = 0; i < 4; i++) {
            nextState.ModuleSlipping[i] = nextState.ModuleSlipProbabilities[i] > 0.5;
        }
        nextState.PoseCovariance = m_poseEstimator.getPoseErrorCovariance();
        m_publishedState = nextState;

        if (m_syncAttachedDrivetrainPose && m_attachedDrivetrain != null) {
            m_attachedDrivetrain.resetPose(estimatedPose);
        }
        Consumer<LearnedSwerveState> cb = m_telemetryConsumer;
        if (cb != null) {
            cb.accept(nextState);
        }
        return estimatedPose;
    }

    /** Return an immutable snapshot of the latest learned swerve state (CTRE SwerveDriveState compatible). */
    public LearnedSwerveState getState() {
        return m_publishedState;
    }

    public Pose2d getPose() {
        return m_poseEstimator.getEstimatedPosition();
    }

    public LearnedSwervePoseEstimator getPoseEstimator() {
        return m_poseEstimator;
    }

    public void resetPose(Pose2d pose) {
        BaseStatusSignal.refreshAll(m_odomSignals);
        Rotation2d rawGyro = Rotation2d.fromDegrees(m_sigYaw.getValueAsDouble());
        double invDriveRatio = TWO_PI / m_config.getDriveRatio();
        double invSteerRatio = TWO_PI / m_config.getSteerRatio();
        double cr = m_config.getCoupleOverRatio();
        double wheelR = m_config.getWheelRadiusMeters();
        SwerveModulePosition[] curPositions = new SwerveModulePosition[4];
        for (int i = 0; i < 4; i++) {
            double azRad = LearnedSwerveOdometry.wrapToPi(m_sigCancoderPos[i].getValueAsDouble() * TWO_PI);
            double drivePosRad = m_sigDrivePos[i].getValueAsDouble() * invDriveRatio;
            double steerPosRad = m_sigSteerPos[i].getValueAsDouble() * invSteerRatio;
            curPositions[i] = new SwerveModulePosition(
                    (drivePosRad - cr * steerPosRad) * wheelR, Rotation2d.fromRadians(azRad));
        }
        m_poseEstimator.resetPosition(rawGyro, curPositions, pose);
        LearnedSwerveState next = m_publishedState.clone();
        next.Pose = pose;
        next.RawHeading = rawGyro;
        m_publishedState = next;
        if (m_syncAttachedDrivetrainPose && m_attachedDrivetrain != null) {
            m_attachedDrivetrain.resetPose(pose);
        }
    }

    public void seedFieldCentric() {
        resetPose(new Pose2d(getPose().getTranslation(), m_operatorForwardDirection));
    }

    public void seedFieldCentric(Rotation2d operatorForwardDirection) {
        m_operatorForwardDirection = Objects.requireNonNull(operatorForwardDirection);
        resetPose(new Pose2d(getPose().getTranslation(), m_operatorForwardDirection));
    }

    public void addVisionMeasurement(Pose2d visionRobotPoseMeters, double timestampSeconds) {
        m_poseEstimator.addVisionMeasurement(visionRobotPoseMeters, timestampSeconds);
        LearnedSwerveState next = m_publishedState.clone();
        next.Pose = m_poseEstimator.getEstimatedPosition();
        next.PoseCovariance = m_poseEstimator.getPoseErrorCovariance();
        m_publishedState = next;
    }

    public void addVisionMeasurement(
            Pose2d visionRobotPoseMeters,
            double timestampSeconds,
            Matrix<N3, N1> visionMeasurementStdDevs) {
        m_poseEstimator.addVisionMeasurement(visionRobotPoseMeters, timestampSeconds, visionMeasurementStdDevs);
        LearnedSwerveState next = m_publishedState.clone();
        next.Pose = m_poseEstimator.getEstimatedPosition();
        next.PoseCovariance = m_poseEstimator.getPoseErrorCovariance();
        m_publishedState = next;
    }

    public void setVisionMeasurementStdDevs(Matrix<N3, N1> visionMeasurementStdDevs) {
        m_poseEstimator.setVisionMeasurementStdDevs(visionMeasurementStdDevs);
    }

    public Optional<Pose2d> samplePoseAt(double timestampSeconds) {
        return m_poseEstimator.sampleAt(timestampSeconds);
    }

    public void registerTelemetry(Consumer<LearnedSwerveState> telemetryFunction) {
        m_telemetryConsumer = telemetryFunction;
    }

    @Override
    public void close() {
        stopCollectorThread();
        m_poseEstimator.close();
    }
}
