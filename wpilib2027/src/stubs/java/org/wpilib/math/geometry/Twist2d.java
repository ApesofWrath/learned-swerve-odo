package org.wpilib.math.geometry;

/** 2027 WPILib SE(2) Lie algebra twist representation. */
public class Twist2d {
    public double dx;
    public double dy;
    public double dtheta;

    public Twist2d() {
        this(0.0, 0.0, 0.0);
    }

    public Twist2d(double dx, double dy, double dtheta) {
        this.dx = dx;
        this.dy = dy;
        this.dtheta = dtheta;
    }

    @Override
    public String toString() {
        return String.format("Twist2d(dx=%.4f, dy=%.4f, dtheta=%.4f)", dx, dy, dtheta);
    }
}
