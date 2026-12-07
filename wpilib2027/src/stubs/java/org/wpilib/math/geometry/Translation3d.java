package org.wpilib.math.geometry;

import java.util.Objects;

/** 2027 WPILib 3D translation representation. */
public class Translation3d {
    public static final Translation3d kZero = new Translation3d(0.0, 0.0, 0.0);

    private final double m_x;
    private final double m_y;
    private final double m_z;

    public Translation3d() {
        this(0.0, 0.0, 0.0);
    }

    public Translation3d(double x, double y, double z) {
        m_x = x;
        m_y = y;
        m_z = z;
    }

    public double getX() {
        return m_x;
    }

    public double getY() {
        return m_y;
    }

    public double getZ() {
        return m_z;
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof Translation3d other)) {
            return false;
        }
        return Math.abs(m_x - other.m_x) < 1e-9
                && Math.abs(m_y - other.m_y) < 1e-9
                && Math.abs(m_z - other.m_z) < 1e-9;
    }

    @Override
    public int hashCode() {
        return Objects.hash(m_x, m_y, m_z);
    }

    @Override
    public String toString() {
        return String.format("Translation3d(x=%.4f, y=%.4f, z=%.4f)", m_x, m_y, m_z);
    }
}
