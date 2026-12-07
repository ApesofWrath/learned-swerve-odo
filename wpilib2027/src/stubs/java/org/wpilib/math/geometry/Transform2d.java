package org.wpilib.math.geometry;

/** 2027 WPILib SE(2) relative transform representation. */
public class Transform2d {
    private final Translation2d m_translation;
    private final Rotation2d m_rotation;

    public Transform2d() {
        this(Translation2d.kZero, Rotation2d.kZero);
    }

    public Transform2d(Translation2d translation, Rotation2d rotation) {
        m_translation = translation;
        m_rotation = rotation;
    }

    public Transform2d(Pose2d initial, Pose2d last) {
        m_translation = last.getTranslation().minus(initial.getTranslation()).rotateBy(initial.getRotation().unaryMinus());
        m_rotation = last.getRotation().minus(initial.getRotation());
    }

    public Translation2d getTranslation() {
        return m_translation;
    }

    public Rotation2d getRotation() {
        return m_rotation;
    }

    public double getX() {
        return m_translation.getX();
    }

    public double getY() {
        return m_translation.getY();
    }
}
