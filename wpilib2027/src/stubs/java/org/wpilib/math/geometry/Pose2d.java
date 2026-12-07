package org.wpilib.math.geometry;

import java.util.Objects;

/** 2027 WPILib SE(2) rigid-body pose representation. */
public class Pose2d {
    public static final Pose2d kZero = new Pose2d();

    private final Translation2d m_translation;
    private final Rotation2d m_rotation;

    public Pose2d() {
        this(Translation2d.kZero, Rotation2d.kZero);
    }

    public Pose2d(Translation2d translation, Rotation2d rotation) {
        m_translation = Objects.requireNonNull(translation);
        m_rotation = Objects.requireNonNull(rotation);
    }

    public Pose2d(double x, double y, Rotation2d rotation) {
        this(new Translation2d(x, y), rotation);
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

    public Pose2d transformBy(Transform2d other) {
        return new Pose2d(
                m_translation.plus(other.getTranslation().rotateBy(m_rotation)),
                other.getRotation().plus(m_rotation));
    }

    public Pose2d exp(Twist2d twist) {
        double dx = twist.dx;
        double dy = twist.dy;
        double dtheta = twist.dtheta;
        double s;
        double c;
        if (Math.abs(dtheta) < 1e-9) {
            s = 1.0 - (dtheta * dtheta) / 6.0;
            c = 0.5 * dtheta;
        } else {
            s = Math.sin(dtheta) / dtheta;
            c = (1.0 - Math.cos(dtheta)) / dtheta;
        }
        Translation2d transform = new Translation2d(dx * s - dy * c, dx * c + dy * s);
        return new Pose2d(
                m_translation.plus(transform.rotateBy(m_rotation)),
                m_rotation.plus(new Rotation2d(dtheta)));
    }

    public Twist2d log(Pose2d end) {
        Transform2d transform = new Transform2d(this, end);
        double dtheta = transform.getRotation().getRadians();
        double halfDtheta = dtheta / 2.0;
        double cosMinusOne = transform.getRotation().getCos() - 1.0;
        double halfThetaByTanOfHalfDtheta;
        if (Math.abs(cosMinusOne) < 1e-9) {
            halfThetaByTanOfHalfDtheta = 1.0 - (dtheta * dtheta) / 12.0;
        } else {
            halfThetaByTanOfHalfDtheta = -(halfDtheta * transform.getRotation().getSin()) / cosMinusOne;
        }
        Translation2d translationPart = transform.getTranslation()
                .rotateBy(new Rotation2d(halfThetaByTanOfHalfDtheta, -halfDtheta))
                .times(Math.hypot(halfThetaByTanOfHalfDtheta, halfDtheta));
        return new Twist2d(translationPart.getX(), translationPart.getY(), dtheta);
    }

    public Pose2d interpolate(Pose2d endValue, double t) {
        if (t <= 0.0) {
            return this;
        }
        if (t >= 1.0) {
            return endValue;
        }
        Twist2d twist = log(endValue);
        return exp(new Twist2d(twist.dx * t, twist.dy * t, twist.dtheta * t));
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof Pose2d other)) {
            return false;
        }
        return m_translation.equals(other.m_translation) && m_rotation.equals(other.m_rotation);
    }

    @Override
    public int hashCode() {
        return Objects.hash(m_translation, m_rotation);
    }

    @Override
    public String toString() {
        return String.format("Pose2d(x=%.4f, y=%.4f, deg=%.2f)", getX(), getY(), m_rotation.getDegrees());
    }
}
