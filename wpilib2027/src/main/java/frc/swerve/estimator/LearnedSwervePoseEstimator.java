package frc.swerve.estimator;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Optional;
import org.wpilib.math.Matrix;
import org.wpilib.math.VecBuilder;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.geometry.Twist2d;
import org.wpilib.math.kinematics.ChassisVelocities;
import org.wpilib.math.kinematics.SwerveDriveKinematics;
import org.wpilib.math.kinematics.SwerveModulePosition;
import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N3;
import org.wpilib.system.Timer;

/**
 * Drop-in replacement for 2027 WPILib {@code org.wpilib.math.estimator.SwerveDrivePoseEstimator}
 * with **GRU-calibrated dynamic covariance vision fusion**.
 *
 * <p>Unlike classical {@code SwerveDrivePoseEstimator}, which assumes fixed per-step wheel
 * odometry standard deviations {@code stateStdDevs} regardless of traction, this estimator rotates
 * the GRU's calibrated per-tick velocity standard deviations {@code (sigma_vx, sigma_vy)} into the
 * field frame, accumulates a full {@code 2x2} anisotropic XY + {@code 1x1} heading error
 * covariance along a 1.5-second pre-allocated ring buffer, and computes a dynamic Kalman gain when
 * latency-compensated AprilTag vision measurements arrive:
 *
 * <ul>
 *   <li>On clean carpet ({@code sigma_v ~ 2.5 cm/s}), pose covariance stays tight and smooths noisy
 *       long-range AprilTag detections.
 *   <li>During wall slides, defender impacts, or field bumps ({@code sigma_v ~ 0.6 - 1.2 m/s}),
 *       pose covariance automatically expands along the slip axis so the very next AprilTag frame
 *       snaps the robot pose back aggressively and replays subsequent twists cleanly.
 * </ul>
 */
public class LearnedSwervePoseEstimator implements AutoCloseable {
    public static final double BUFFER_DURATION_SECONDS = 1.5;
    private static final int RING_CAPACITY = 128; // > 1.5 s at 50 Hz (75 samples) with zero allocations
    private static final double DEFAULT_SLIP_CORR_TIME_SEC = 1.5;

    private final LearnedSwerveOdometry m_odometry;
    private final double m_slipCorrTimeSec;
    private final double m_qXyFloor;
    private final double m_qThetaFloor;

    private final double[] m_defaultVisionVar = new double[3];
    private Pose2d m_poseEstimate;
    private double m_pXx = 1e-4;
    private double m_pXy = 0.0;
    private double m_pYy = 1e-4;
    private double m_pTt = 1e-5;
    private double m_lastTimeSeconds = Double.NaN;

    // Zero-allocation circular history buffer for 1.5 s latency compensation & twist replay
    private static final class HistorySlot {
        double timestamp;
        Pose2d estPose = Pose2d.kZero;
        double pXx;
        double pXy;
        double pYy;
        double pTt;
        double dxBody;
        double dyBody;
        double dtheta;
        double sigmaVx;
        double sigmaVy;
        double sigmaOmega;
        double meanSlip;
        double dt;
    }

    private final HistorySlot[] m_ring = new HistorySlot[RING_CAPACITY];
    private int m_head = 0; // index of oldest element
    private int m_size = 0; // number of valid elements
    private final Twist2d m_replayTwist = new Twist2d();
    private final double[] m_qScratch = new double[4];

    public LearnedSwervePoseEstimator(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters,
            Matrix<N3, N1> stateStdDevs,
            Matrix<N3, N1> visionMeasurementStdDevs,
            RobotEstimatorConfig config,
            EstimatorBackend backend) {
        m_odometry = new LearnedSwerveOdometry(
                kinematics, gyroAngle, modulePositions, initialPoseMeters, config, backend);
        m_slipCorrTimeSec = DEFAULT_SLIP_CORR_TIME_SEC;
        if (stateStdDevs != null) {
            double sx = stateStdDevs.get(0, 0);
            double st = stateStdDevs.get(2, 0);
            m_qXyFloor = Math.min(1e-6, (sx * 0.02) * (sx * 0.02));
            m_qThetaFloor = Math.min(1e-7, (st * 0.02) * (st * 0.02));
        } else {
            m_qXyFloor = 1e-7;
            m_qThetaFloor = 1e-8;
        }
        setVisionMeasurementStdDevs(
                visionMeasurementStdDevs != null
                        ? visionMeasurementStdDevs
                        : VecBuilder.fill(0.5, 0.5, Math.toRadians(30.0)));
        m_poseEstimate = initialPoseMeters;
        for (int i = 0; i < RING_CAPACITY; i++) {
            m_ring[i] = new HistorySlot();
        }
    }

    public LearnedSwervePoseEstimator(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters,
            RobotEstimatorConfig config,
            EstimatorBackend backend) {
        this(
                kinematics,
                gyroAngle,
                modulePositions,
                initialPoseMeters,
                VecBuilder.fill(0.05, 0.05, Math.toRadians(2.0)),
                VecBuilder.fill(0.5, 0.5, Math.toRadians(30.0)),
                config,
                backend);
    }

    /** Convenience constructor loading config and model bundle directly from {@code deployDirectory}. */
    public LearnedSwervePoseEstimator(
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
                LearnedSwerveOdometry.loadDefaultBackend(deployDirectory));
    }

    public LearnedSwervePoseEstimator(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters,
            Matrix<N3, N1> stateStdDevs,
            Matrix<N3, N1> visionMeasurementStdDevs,
            Path deployDirectory)
            throws IOException {
        this(
                kinematics,
                gyroAngle,
                modulePositions,
                initialPoseMeters,
                stateStdDevs,
                visionMeasurementStdDevs,
                RobotEstimatorConfig.fromDeployDirectory(deployDirectory),
                LearnedSwerveOdometry.loadDefaultBackend(deployDirectory));
    }

    public LearnedSwerveOdometry getOdometry() {
        return m_odometry;
    }

    // -------------------------------------------------------------------------
    // Exact 2027 WPILib SwerveDrivePoseEstimator API
    // -------------------------------------------------------------------------

    public final void setVisionMeasurementStdDevs(Matrix<N3, N1> visionMeasurementStdDevs) {
        double sx = visionMeasurementStdDevs.get(0, 0);
        double sy = visionMeasurementStdDevs.get(1, 0);
        double st = visionMeasurementStdDevs.get(2, 0);
        m_defaultVisionVar[0] = Math.max(sx * sx, 1e-8);
        m_defaultVisionVar[1] = Math.max(sy * sy, 1e-8);
        m_defaultVisionVar[2] = Math.max(st * st, 1e-8);
    }

    public void resetPosition(
            Rotation2d gyroAngle, SwerveModulePosition[] modulePositions, Pose2d poseMeters) {
        m_odometry.resetPosition(gyroAngle, modulePositions, poseMeters);
        m_poseEstimate = poseMeters;
        resetCovarianceAndBuffer();
    }

    public void resetPose(Pose2d poseMeters) {
        m_odometry.resetPose(poseMeters);
        m_poseEstimate = poseMeters;
        resetCovarianceAndBuffer();
    }

    public void resetTranslation(Translation2d translation) {
        m_odometry.resetTranslation(translation);
        m_poseEstimate = new Pose2d(translation, m_poseEstimate.getRotation());
        m_pXx = 1e-4;
        m_pXy = 0.0;
        m_pYy = 1e-4;
        m_size = 0;
    }

    public void resetRotation(Rotation2d rotation) {
        m_odometry.resetRotation(rotation);
        m_poseEstimate = new Pose2d(m_poseEstimate.getTranslation(), rotation);
        m_pTt = 1e-5;
        m_size = 0;
    }

    private void resetCovarianceAndBuffer() {
        m_pXx = 1e-4;
        m_pXy = 0.0;
        m_pYy = 1e-4;
        m_pTt = 1e-5;
        m_lastTimeSeconds = Double.NaN;
        m_size = 0;
        m_head = 0;
    }

    public Pose2d getEstimatedPosition() {
        return m_poseEstimate;
    }

    public Optional<Pose2d> sampleAt(double timestampSeconds) {
        if (m_size == 0) {
            return Optional.empty();
        }
        HistorySlot oldest = slotAt(0);
        HistorySlot newest = slotAt(m_size - 1);
        if (timestampSeconds < oldest.timestamp) {
            return Optional.empty();
        }
        if (timestampSeconds >= newest.timestamp) {
            return Optional.of(newest.estPose);
        }
        for (int i = 0; i < m_size - 1; i++) {
            HistorySlot a = slotAt(i);
            HistorySlot b = slotAt(i + 1);
            if (timestampSeconds >= a.timestamp && timestampSeconds <= b.timestamp) {
                double span = b.timestamp - a.timestamp;
                double frac = span <= 1e-9 ? 0.0 : (timestampSeconds - a.timestamp) / span;
                return Optional.of(a.estPose.interpolate(b.estPose, frac));
            }
        }
        return Optional.of(newest.estPose);
    }

    public Pose2d update(Rotation2d gyroAngle, SwerveModulePosition[] wheelPositions) {
        return updateWithTime(Timer.getTimestamp(), gyroAngle, wheelPositions);
    }

    public Pose2d updateWithTime(
            double currentTimeSeconds, Rotation2d gyroAngle, SwerveModulePosition[] wheelPositions) {
        double dt = prepareStepDt(currentTimeSeconds);
        double prevOdomYaw = m_odometry.getPoseMeters().getRotation().getRadians();
        m_odometry.updateWithDt(gyroAngle, wheelPositions, dt);
        double newOdomYaw = m_odometry.getPoseMeters().getRotation().getRadians();
        double dtheta = LearnedSwerveOdometry.wrapToPi(newOdomYaw - prevOdomYaw);
        propagateStep(
                currentTimeSeconds,
                dt,
                m_odometry.estimatedVelocityX() * dt,
                m_odometry.estimatedVelocityY() * dt,
                dtheta,
                m_odometry.velocityStdDev(0),
                m_odometry.velocityStdDev(1),
                m_odometry.velocityStdDev(2),
                m_odometry.meanSlipProbability());
        return m_poseEstimate;
    }

    /** Full-fidelity timestamped update accepting raw CAN FD sensors + module commands. */
    public Pose2d updateWithTime(
            double currentTimeSeconds, SensorSnapshot sensors, ModuleCommandSnapshot commands) {
        double dt = prepareStepDt(currentTimeSeconds);
        double prevOdomYaw = m_odometry.getPoseMeters().getRotation().getRadians();
        m_odometry.update(sensors, commands, dt);
        double newOdomYaw = m_odometry.getPoseMeters().getRotation().getRadians();
        double dtheta = LearnedSwerveOdometry.wrapToPi(newOdomYaw - prevOdomYaw);
        propagateStep(
                currentTimeSeconds,
                dt,
                m_odometry.estimatedVelocityX() * dt,
                m_odometry.estimatedVelocityY() * dt,
                dtheta,
                m_odometry.velocityStdDev(0),
                m_odometry.velocityStdDev(1),
                m_odometry.velocityStdDev(2),
                m_odometry.meanSlipProbability());
        return m_poseEstimate;
    }

    private double prepareStepDt(double currentTimeSeconds) {
        double nominal = m_odometry.getConfig().getControlDtSeconds();
        if (Double.isNaN(m_lastTimeSeconds)) {
            appendHistory(
                    currentTimeSeconds - nominal,
                    m_poseEstimate,
                    m_pXx,
                    m_pXy,
                    m_pYy,
                    m_pTt,
                    0.0,
                    0.0,
                    0.0,
                    0.02,
                    0.02,
                    0.01,
                    0.0,
                    0.0);
            return nominal;
        }
        return Math.max(currentTimeSeconds - m_lastTimeSeconds, 1e-5);
    }

    private void computeFieldStepQ(
            double yawRad,
            double dt,
            double sigVx,
            double sigVy,
            double sigW,
            double meanSlip,
            double[] out4) {
        double corrTime = dt + 2.0 * m_slipCorrTimeSec * meanSlip;
        double factor = corrTime * dt;
        double qx = factor * (sigVx * sigVx) + m_qXyFloor;
        double qy = factor * (sigVy * sigVy) + m_qXyFloor;
        double qt = factor * (sigW * sigW) + m_qThetaFloor;
        double c = Math.cos(yawRad);
        double s = Math.sin(yawRad);
        out4[0] = c * c * qx + s * s * qy;
        out4[1] = c * s * (qx - qy);
        out4[2] = s * s * qx + c * c * qy;
        out4[3] = qt;
    }

    private void propagateStep(
            double currentTimeSeconds,
            double dt,
            double dxBody,
            double dyBody,
            double dtheta,
            double sigVx,
            double sigVy,
            double sigOmega,
            double meanSlip) {
        double yaw = m_poseEstimate.getRotation().getRadians();
        computeFieldStepQ(yaw, dt, sigVx, sigVy, sigOmega, meanSlip, m_qScratch);

        m_replayTwist.dx = dxBody;
        m_replayTwist.dy = dyBody;
        m_replayTwist.dtheta = dtheta;
        m_poseEstimate = m_poseEstimate.exp(m_replayTwist);

        m_pXx += m_qScratch[0];
        m_pXy += m_qScratch[1];
        m_pYy += m_qScratch[2];
        m_pTt += m_qScratch[3];
        m_lastTimeSeconds = currentTimeSeconds;

        appendHistory(
                currentTimeSeconds,
                m_poseEstimate,
                m_pXx,
                m_pXy,
                m_pYy,
                m_pTt,
                dxBody,
                dyBody,
                dtheta,
                sigVx,
                sigVy,
                sigOmega,
                meanSlip,
                dt);

        // Evict samples older than 1.5 s while keeping at least 2 samples for interpolation
        double cutoff = currentTimeSeconds - BUFFER_DURATION_SECONDS;
        while (m_size > 2 && slotAt(0).timestamp < cutoff) {
            m_head = (m_head + 1) % RING_CAPACITY;
            m_size--;
        }
    }

    public void addVisionMeasurement(Pose2d visionRobotPoseMeters, double timestampSeconds) {
        fuseVisionMeasurement(
                visionRobotPoseMeters,
                timestampSeconds,
                m_defaultVisionVar[0],
                m_defaultVisionVar[1],
                m_defaultVisionVar[2]);
    }

    public void addVisionMeasurement(
            Pose2d visionRobotPoseMeters,
            double timestampSeconds,
            Matrix<N3, N1> visionMeasurementStdDevs) {
        double sx = visionMeasurementStdDevs.get(0, 0);
        double sy = visionMeasurementStdDevs.get(1, 0);
        double st = visionMeasurementStdDevs.get(2, 0);
        fuseVisionMeasurement(
                visionRobotPoseMeters,
                timestampSeconds,
                Math.max(sx * sx, 1e-8),
                Math.max(sy * sy, 1e-8),
                Math.max(st * st, 1e-8));
    }

    private void fuseVisionMeasurement(
            Pose2d visionPose, double timestampSeconds, double rx, double ry, double rt) {
        if (m_size == 0) {
            return;
        }
        HistorySlot oldest = slotAt(0);
        if (timestampSeconds < oldest.timestamp - 1e-9) {
            return;
        }
        HistorySlot newest = slotAt(m_size - 1);

        int idxAfter;
        Pose2d poseAt;
        double pXx;
        double pXy;
        double pYy;
        double pTt;
        double remFrac = 0.0;

        if (timestampSeconds >= newest.timestamp) {
            idxAfter = m_size;
            poseAt = newest.estPose;
            pXx = newest.pXx;
            pXy = newest.pXy;
            pYy = newest.pYy;
            pTt = newest.pTt;
        } else {
            idxAfter = m_size - 1;
            for (int i = 0; i < m_size - 1; i++) {
                if (timestampSeconds >= slotAt(i).timestamp && timestampSeconds <= slotAt(i + 1).timestamp) {
                    idxAfter = i + 1;
                    break;
                }
            }
            HistorySlot a = slotAt(idxAfter - 1);
            HistorySlot b = slotAt(idxAfter);
            double span = b.timestamp - a.timestamp;
            double frac = span <= 1e-9 ? 0.0 : (timestampSeconds - a.timestamp) / span;
            remFrac = 1.0 - frac;
            poseAt = a.estPose.interpolate(b.estPose, frac);
            pXx = remFrac * a.pXx + frac * b.pXx;
            pXy = remFrac * a.pXy + frac * b.pXy;
            pYy = remFrac * a.pYy + frac * b.pYy;
            pTt = remFrac * a.pTt + frac * b.pTt;
        }

        // Anisotropic 2x2 XY Kalman update + 1x1 heading Kalman update at timestampSeconds
        double dx = visionPose.getX() - poseAt.getX();
        double dy = visionPose.getY() - poseAt.getY();
        double dth = visionPose.getRotation().minus(poseAt.getRotation()).getRadians();

        double s00 = pXx + rx;
        double s01 = pXy;
        double s11 = pYy + ry;
        double det = Math.max(s00 * s11 - s01 * s01, 1e-12);
        double inv00 = s11 / det;
        double inv01 = -s01 / det;
        double inv11 = s00 / det;

        double k00 = pXx * inv00 + pXy * inv01;
        double k01 = pXx * inv01 + pXy * inv11;
        double k10 = pXy * inv00 + pYy * inv01;
        double k11 = pXy * inv01 + pYy * inv11;

        double updX = poseAt.getX() + k00 * dx + k01 * dy;
        double updY = poseAt.getY() + k10 * dx + k11 * dy;
        double curPXx = Math.max((1.0 - k00) * pXx - k01 * pXy, 1e-9);
        double pXyA = (1.0 - k00) * pXy - k01 * pYy;
        double pXyB = -k10 * pXx + (1.0 - k11) * pXy;
        double curPXy = 0.5 * (pXyA + pXyB);
        double curPYy = Math.max(-k10 * pXy + (1.0 - k11) * pYy, 1e-9);

        double kt = pTt / (pTt + rt);
        double updTh = LearnedSwerveOdometry.wrapToPi(poseAt.getRotation().getRadians() + kt * dth);
        double curPTt = Math.max((1.0 - kt) * pTt, 1e-9);

        Pose2d curPose = new Pose2d(updX, updY, Rotation2d.fromRadians(updTh));

        if (idxAfter == m_size) {
            newest.estPose = curPose;
            newest.pXx = curPXx;
            newest.pXy = curPXy;
            newest.pYy = curPYy;
            newest.pTt = curPTt;
        } else {
            // Replay remainder of bracketing interval + all subsequent history entries up to now
            HistorySlot first = slotAt(idxAfter);
            double th = curPose.getRotation().getRadians();
            computeFieldStepQ(
                    th,
                    first.dt * remFrac,
                    first.sigmaVx,
                    first.sigmaVy,
                    first.sigmaOmega,
                    first.meanSlip,
                    m_qScratch);
            m_replayTwist.dx = first.dxBody * remFrac;
            m_replayTwist.dy = first.dyBody * remFrac;
            m_replayTwist.dtheta = first.dtheta * remFrac;
            curPose = curPose.exp(m_replayTwist);
            curPXx += m_qScratch[0];
            curPXy += m_qScratch[1];
            curPYy += m_qScratch[2];
            curPTt += m_qScratch[3];
            first.estPose = curPose;
            first.pXx = curPXx;
            first.pXy = curPXy;
            first.pYy = curPYy;
            first.pTt = curPTt;

            for (int j = idxAfter + 1; j < m_size; j++) {
                HistorySlot rec = slotAt(j);
                th = curPose.getRotation().getRadians();
                computeFieldStepQ(
                        th, rec.dt, rec.sigmaVx, rec.sigmaVy, rec.sigmaOmega, rec.meanSlip, m_qScratch);
                m_replayTwist.dx = rec.dxBody;
                m_replayTwist.dy = rec.dyBody;
                m_replayTwist.dtheta = rec.dtheta;
                curPose = curPose.exp(m_replayTwist);
                curPXx += m_qScratch[0];
                curPXy += m_qScratch[1];
                curPYy += m_qScratch[2];
                curPTt += m_qScratch[3];
                rec.estPose = curPose;
                rec.pXx = curPXx;
                rec.pXy = curPXy;
                rec.pYy = curPYy;
                rec.pTt = curPTt;
            }
        }

        m_poseEstimate = curPose;
        m_pXx = curPXx;
        m_pXy = curPXy;
        m_pYy = curPYy;
        m_pTt = curPTt;
    }

    private HistorySlot slotAt(int logicalIndex) {
        return m_ring[(m_head + logicalIndex) % RING_CAPACITY];
    }

    private void appendHistory(
            double timestamp,
            Pose2d estPose,
            double pXx,
            double pXy,
            double pYy,
            double pTt,
            double dxBody,
            double dyBody,
            double dtheta,
            double sigVx,
            double sigVy,
            double sigOmega,
            double meanSlip,
            double dt) {
        HistorySlot slot;
        if (m_size == RING_CAPACITY) {
            slot = m_ring[m_head];
            m_head = (m_head + 1) % RING_CAPACITY;
        } else {
            slot = m_ring[(m_head + m_size) % RING_CAPACITY];
            m_size++;
        }
        slot.timestamp = timestamp;
        slot.estPose = estPose;
        slot.pXx = pXx;
        slot.pXy = pXy;
        slot.pYy = pYy;
        slot.pTt = pTt;
        slot.dxBody = dxBody;
        slot.dyBody = dyBody;
        slot.dtheta = dtheta;
        slot.sigmaVx = sigVx;
        slot.sigmaVy = sigVy;
        slot.sigmaOmega = sigOmega;
        slot.meanSlip = meanSlip;
        slot.dt = dt;
    }

    // -------------------------------------------------------------------------
    // Rich Covariance & Slip Diagnostics
    // -------------------------------------------------------------------------

    /** Current field-frame 3x3 pose error covariance {@code [x, y, theta]} in {@code [m^2, rad^2]}. */
    public Matrix<N3, N3> getPoseErrorCovariance() {
        return new Matrix<>(
                N3.instance,
                N3.instance,
                new double[] {
                    m_pXx, m_pXy, 0.0,
                    m_pXy, m_pYy, 0.0,
                    0.0, 0.0, m_pTt
                });
    }

    public ChassisVelocities getEstimatedVelocities() {
        return m_odometry.getEstimatedVelocities();
    }

    public double[] getVelocityStdDevs() {
        return m_odometry.getVelocityStdDevs();
    }

    public double[] getModuleSlipProbabilities() {
        return m_odometry.getModuleSlipProbabilities();
    }

    public boolean isModuleSlipping(int moduleIndex) {
        return m_odometry.isModuleSlipping(moduleIndex);
    }

    @Override
    public void close() {
        m_odometry.close();
    }
}
