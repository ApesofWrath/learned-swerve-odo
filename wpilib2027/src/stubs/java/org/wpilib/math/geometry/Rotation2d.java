package org.wpilib.math.geometry;

import java.util.Objects;

/** 2027 WPILib 2D rotation representation (compile/test shim matching org.wpilib.math.geometry.Rotation2d). */
public class Rotation2d {
    public static final Rotation2d kZero = new Rotation2d(0.0);

    private final double m_value;
    private final double m_cos;
    private final double m_sin;

    public Rotation2d() {
        this(0.0);
    }

    public Rotation2d(double radians) {
        m_value = radians;
        m_cos = Math.cos(radians);
        m_sin = Math.sin(radians);
    }

    public Rotation2d(double x, double y) {
        double mag = Math.hypot(x, y);
        if (mag > 1e-6) {
            m_sin = y / mag;
            m_cos = x / mag;
        } else {
            m_sin = 0.0;
            m_cos = 1.0;
        }
        m_value = Math.atan2(m_sin, m_cos);
    }

    public static Rotation2d fromRadians(double radians) {
        return new Rotation2d(radians);
    }

    public static Rotation2d fromDegrees(double degrees) {
        return new Rotation2d(Math.toRadians(degrees));
    }

    public static Rotation2d fromRotations(double rotations) {
        return new Rotation2d(rotations * 2.0 * Math.PI);
    }

    public double getRadians() {
        return m_value;
    }

    public double getDegrees() {
        return Math.toDegrees(m_value);
    }

    public double getRotations() {
        return m_value / (2.0 * Math.PI);
    }

    public double getCos() {
        return m_cos;
    }

    public double getSin() {
        return m_sin;
    }

    public Rotation2d plus(Rotation2d other) {
        return rotateBy(other);
    }

    public Rotation2d minus(Rotation2d other) {
        return rotateBy(other.unaryMinus());
    }

    public Rotation2d unaryMinus() {
        return new Rotation2d(-m_value);
    }

    public Rotation2d rotateBy(Rotation2d other) {
        return new Rotation2d(
                m_cos * other.m_cos - m_sin * other.m_sin,
                m_cos * other.m_sin + m_sin * other.m_cos);
    }

    public Rotation2d interpolate(Rotation2d endValue, double t) {
        double clamped = Math.max(0.0, Math.min(1.0, t));
        return plus(new Rotation2d(endValue.minus(this).getRadians() * clamped));
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof Rotation2d other)) {
            return false;
        }
        return Math.hypot(m_cos - other.m_cos, m_sin - other.m_sin) < 1e-9;
    }

    @Override
    public int hashCode() {
        return Objects.hash(m_value);
    }

    @Override
    public String toString() {
        return String.format("Rotation2d(rad=%.4f, deg=%.2f)", m_value, getDegrees());
    }
}
