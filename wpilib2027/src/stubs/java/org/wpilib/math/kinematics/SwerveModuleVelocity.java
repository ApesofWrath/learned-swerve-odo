package org.wpilib.math.kinematics;

import org.wpilib.math.geometry.Rotation2d;

/** 2027 WPILib swerve module linear speed and steering angle. */
public class SwerveModuleVelocity {
    public double velocity;
    public Rotation2d angle;

    public SwerveModuleVelocity() {
        this(0.0, Rotation2d.kZero);
    }

    public SwerveModuleVelocity(double velocity, Rotation2d angle) {
        this.velocity = velocity;
        this.angle = angle;
    }

    public SwerveModuleVelocity optimize(Rotation2d currentAngle) {
        Rotation2d delta = angle.minus(currentAngle);
        if (Math.abs(delta.getDegrees()) > 90.0) {
            return new SwerveModuleVelocity(-velocity, angle.rotateBy(Rotation2d.fromDegrees(180.0)));
        }
        return new SwerveModuleVelocity(velocity, angle);
    }

    public SwerveModuleVelocity cosineScale(Rotation2d currentAngle) {
        return new SwerveModuleVelocity(velocity * angle.minus(currentAngle).getCos(), angle);
    }

    @Override
    public String toString() {
        return String.format("SwerveModuleVelocity(v=%.4f m/s, deg=%.2f)", velocity, angle.getDegrees());
    }
}
