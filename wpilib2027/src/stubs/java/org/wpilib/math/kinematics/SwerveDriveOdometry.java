package org.wpilib.math.kinematics;

import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.geometry.Twist2d;

/** 2027 WPILib classical SwerveDriveOdometry (for API parity & benchmark comparison). */
public class SwerveDriveOdometry {
    private final SwerveDriveKinematics m_kinematics;
    private Pose2d m_poseMeters;
    private Rotation2d m_gyroOffset;
    private Rotation2d m_previousAngle;
    private final SwerveModulePosition[] m_previousModulePositions;

    public SwerveDriveOdometry(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions,
            Pose2d initialPoseMeters) {
        m_kinematics = kinematics;
        m_poseMeters = initialPoseMeters;
        m_gyroOffset = m_poseMeters.getRotation().minus(gyroAngle);
        m_previousAngle = m_poseMeters.getRotation();
        m_previousModulePositions = new SwerveModulePosition[modulePositions.length];
        for (int i = 0; i < modulePositions.length; i++) {
            m_previousModulePositions[i] = modulePositions[i].copy();
        }
    }

    public SwerveDriveOdometry(
            SwerveDriveKinematics kinematics,
            Rotation2d gyroAngle,
            SwerveModulePosition[] modulePositions) {
        this(kinematics, gyroAngle, modulePositions, Pose2d.kZero);
    }

    public void resetPosition(
            Rotation2d gyroAngle, SwerveModulePosition[] modulePositions, Pose2d poseMeters) {
        m_poseMeters = poseMeters;
        m_previousAngle = poseMeters.getRotation();
        m_gyroOffset = m_poseMeters.getRotation().minus(gyroAngle);
        for (int i = 0; i < modulePositions.length; i++) {
            m_previousModulePositions[i] = modulePositions[i].copy();
        }
    }

    public void resetPose(Pose2d poseMeters) {
        m_gyroOffset = m_gyroOffset.plus(poseMeters.getRotation().minus(m_poseMeters.getRotation()));
        m_poseMeters = poseMeters;
        m_previousAngle = poseMeters.getRotation();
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

    public Pose2d update(Rotation2d gyroAngle, SwerveModulePosition[] modulePositions) {
        Rotation2d angle = gyroAngle.plus(m_gyroOffset);
        Twist2d twist = m_kinematics.toTwist2d(m_previousModulePositions, modulePositions);
        twist.dtheta = angle.minus(m_previousAngle).getRadians();
        Pose2d newPose = m_poseMeters.exp(twist);
        m_previousAngle = angle;
        m_poseMeters = new Pose2d(newPose.getTranslation(), angle);
        for (int i = 0; i < modulePositions.length; i++) {
            m_previousModulePositions[i] = modulePositions[i].copy();
        }
        return m_poseMeters;
    }
}
