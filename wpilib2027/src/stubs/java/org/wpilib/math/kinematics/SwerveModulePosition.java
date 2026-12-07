package org.wpilib.math.kinematics;

import org.wpilib.math.geometry.Rotation2d;

/** 2027 WPILib swerve module wheel distance and steering angle. */
public class SwerveModulePosition {
    public double distanceMeters;
    public Rotation2d angle;

    public SwerveModulePosition() {
        this(0.0, Rotation2d.kZero);
    }

    public SwerveModulePosition(double distanceMeters, Rotation2d angle) {
        this.distanceMeters = distanceMeters;
        this.angle = angle;
    }

    public SwerveModulePosition copy() {
        return new SwerveModulePosition(distanceMeters, angle);
    }

    public SwerveModulePosition interpolate(SwerveModulePosition endValue, double t) {
        double c = Math.max(0.0, Math.min(1.0, t));
        return new SwerveModulePosition(
                distanceMeters + (endValue.distanceMeters - distanceMeters) * c,
                angle.interpolate(endValue.angle, c));
    }

    @Override
    public String toString() {
        return String.format("SwerveModulePosition(dist=%.4f m, deg=%.2f)", distanceMeters, angle.getDegrees());
    }
}
