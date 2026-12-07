package org.wpilib.math.geometry;

import java.util.Objects;

/** 2027 WPILib 2D translation representation. */
public class Translation2d {
    public static final Translation2d kZero = new Translation2d(0.0, 0.0);

    private final double m_x;
    private final double m_y;

    public Translation2d() {
        this(0.0, 0.0);
    }

    public Translation2d(double x, double y) {
        m_x = x;
        m_y = y;
    }

    public Translation2d(double distance, Rotation2d angle) {
        m_x = distance * angle.getCos();
        m_y = distance * angle.getSin();
    }

    public double getX() {
        return m_x;
    }

    public double getY() {
        return m_y;
    }

    public double getNorm() {
        return Math.hypot(m_x, m_y);
    }

    public Translation2d plus(Translation2d other) {
        return new Translation2d(m_x + other.m_x, m_y + other.m_y);
    }

    public Translation2d minus(Translation2d other) {
        return new Translation2d(m_x - other.m_x, m_y - other.m_y);
    }

    public Translation2d unaryMinus() {
        return new Translation2d(-m_x, -m_y);
    }

    public Translation2d times(double scalar) {
        return new Translation2d(m_x * scalar, m_y * scalar);
    }

    public Translation2d rotateBy(Rotation2d other) {
        return new Translation2d(
                m_x * other.getCos() - m_y * other.getSin(),
                m_x * other.getSin() + m_y * other.getCos());
    }

    public Translation2d interpolate(Translation2d endValue, double t) {
        double c = Math.max(0.0, Math.min(1.0, t));
        return new Translation2d(m_x + (endValue.m_x - m_x) * c, m_y + (endValue.m_y - m_y) * c);
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof Translation2d other)) {
            return false;
        }
        return Math.abs(m_x - other.m_x) < 1e-9 && Math.abs(m_y - other.m_y) < 1e-9;
    }

    @Override
    public int hashCode() {
        return Objects.hash(m_x, m_y);
    }

    @Override
    public String toString() {
        return String.format("Translation2d(x=%.4f, y=%.4f)", m_x, m_y);
    }
}
