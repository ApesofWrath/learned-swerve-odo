package org.wpilib.math.estimator;

import java.util.Map;
import java.util.Optional;
import org.wpilib.math.Matrix;
import org.wpilib.math.VecBuilder;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Transform2d;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.geometry.Twist2d;
import org.wpilib.math.interpolation.TimeInterpolatableBuffer;
import org.wpilib.math.kinematics.SwerveDriveKinematics;
import org.wpilib.math.kinematics.SwerveDriveOdometry;
import org.wpilib.math.kinematics.SwerveModulePosition;
import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N3;
import org.wpilib.system.Timer;

/** 2027 WPILib classical static-covariance SwerveDrivePoseEstimator (for API & benchmark comparison). */
public class SwerveDrivePoseEstimator {
    private static final double kBufferDuration = 1.5;
    private final SwerveDriveOdometry m_odometry;
    private final double[] m_q = new double[3];
    private final double[] m_visionK = new double[3];
    private final TimeInterpolatableBuffer<Pose2d> m_odometryPoseBuffer =
            TimeInterpolatableBuffer.createBuffer(kBufferDuration);
    private Pose2d m_poseEstimate;

    public SwerveDrivePoseEstimator(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters) {
        this(
                kinematics,
                gyroAngle,
                modulePositions,
                initialPoseMeters,
                VecBuilder.fill(0.1, 0.1, 0.1),
                VecBuilder.fill(0.9, 0.9, 0.9));
    }

    public SwerveDrivePoseEstimator(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters,
            Matrix<N3, N1> stateStdDevs,
            Matrix<N3, N1> visionMeasurementStdDevs) {
        m_odometry = new SwerveDriveOdometry(kinematics, gyroAngle, modulePositions, initialPoseMeters);
        m_poseEstimate = initialPoseMeters;
        for (int i = 0; i < 3; ++i) {
            m_q[i] = stateStdDevs.get(i, 0) * stateStdDevs.get(i, 0);
        }
        setVisionMeasurementStdDevs(visionMeasurementStdDevs);
    }

    public final void setVisionMeasurementStdDevs(Matrix<N3, N1> visionMeasurementStdDevs) {
        double[] r = new double[3];
        for (int i = 0; i < 3; ++i) {
            r[i] = visionMeasurementStdDevs.get(i, 0) * visionMeasurementStdDevs.get(i, 0);
        }
        for (int row = 0; row < 3; ++row) {
            if (m_q[row] == 0.0) {
                m_visionK[row] = 0.0;
            } else {
                m_visionK[row] = m_q[row] / (m_q[row] + Math.sqrt(m_q[row] * r[row]));
            }
        }
    }

    public void resetPosition(
            Rotation2d gyroAngle, SwerveModulePosition[] modulePositions, Pose2d poseMeters) {
        m_odometry.resetPosition(gyroAngle, modulePositions, poseMeters);
        m_odometryPoseBuffer.clear();
        m_poseEstimate = poseMeters;
    }

    public void resetPose(Pose2d poseMeters) {
        m_odometry.resetPose(poseMeters);
        m_odometryPoseBuffer.clear();
        m_poseEstimate = poseMeters;
    }

    public void resetTranslation(Translation2d translation) {
        m_odometry.resetTranslation(translation);
        m_odometryPoseBuffer.clear();
        m_poseEstimate = new Pose2d(translation, m_poseEstimate.getRotation());
    }

    public void resetRotation(Rotation2d rotation) {
        m_odometry.resetRotation(rotation);
        m_odometryPoseBuffer.clear();
        m_poseEstimate = new Pose2d(m_poseEstimate.getTranslation(), rotation);
    }

    public Pose2d getEstimatedPosition() {
        return m_poseEstimate;
    }

    public Optional<Pose2d> sampleAt(double timestampSeconds) {
        Optional<Pose2d> sample = m_odometryPoseBuffer.getSample(timestampSeconds);
        if (sample.isEmpty()) {
            return Optional.empty();
        }
        Transform2d odomToEst = new Transform2d(m_odometry.getPoseMeters(), m_poseEstimate);
        return Optional.of(sample.get().transformBy(odomToEst));
    }

    public void addVisionMeasurement(Pose2d visionRobotPoseMeters, double timestampSeconds) {
        var buf = m_odometryPoseBuffer.getInternalBuffer();
        if (buf.isEmpty() || buf.firstKey() > timestampSeconds) {
            return;
        }
        Optional<Pose2d> odomSample = m_odometryPoseBuffer.getSample(timestampSeconds);
        if (odomSample.isEmpty()) {
            return;
        }
        Transform2d odomToNow = new Transform2d(odomSample.get(), m_odometry.getPoseMeters());
        Transform2d nowToOdom = new Transform2d(m_odometry.getPoseMeters(), odomSample.get());
        Pose2d estAtTime = m_poseEstimate.transformBy(nowToOdom);
        Twist2d twist = estAtTime.log(visionRobotPoseMeters);
        Twist2d scaled = new Twist2d(
                m_visionK[0] * twist.dx, m_visionK[1] * twist.dy, m_visionK[2] * twist.dtheta);
        m_poseEstimate = estAtTime.exp(scaled).transformBy(odomToNow);
    }

    public void addVisionMeasurement(
            Pose2d visionRobotPoseMeters,
            double timestampSeconds,
            Matrix<N3, N1> visionMeasurementStdDevs) {
        setVisionMeasurementStdDevs(visionMeasurementStdDevs);
        addVisionMeasurement(visionRobotPoseMeters, timestampSeconds);
    }

    public Pose2d update(Rotation2d gyroAngle, SwerveModulePosition[] wheelPositions) {
        return updateWithTime(Timer.getTimestamp(), gyroAngle, wheelPositions);
    }

    public Pose2d updateWithTime(
            double currentTimeSeconds, Rotation2d gyroAngle, SwerveModulePosition[] wheelPositions) {
        Pose2d prevOdom = m_odometry.getPoseMeters();
        Pose2d currOdom = m_odometry.update(gyroAngle, wheelPositions);
        m_odometryPoseBuffer.addSample(currentTimeSeconds, currOdom);
        m_poseEstimate = m_poseEstimate.exp(prevOdom.log(currOdom));
        return m_poseEstimate;
    }
}
