package org.wpilib.math.kinematics;

import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation2d;

/** 2027 WPILib 2D chassis linear & angular velocity vector. */
public class ChassisVelocities {
    public double vx;
    public double vy;
    public double omega;

    public ChassisVelocities() {
        this(0.0, 0.0, 0.0);
    }

    public ChassisVelocities(double vx, double vy, double omega) {
        this.vx = vx;
        this.vy = vy;
        this.omega = omega;
    }

    public static ChassisVelocities fromFieldRelativeVelocities(
            double vx, double vy, double omega, Rotation2d robotAngle) {
        Translation2d rotated = new Translation2d(vx, vy).rotateBy(robotAngle.unaryMinus());
        return new ChassisVelocities(rotated.getX(), rotated.getY(), omega);
    }

    public static ChassisVelocities fromFieldRelativeVelocities(
            ChassisVelocities fieldRelative, Rotation2d robotAngle) {
        return fromFieldRelativeVelocities(fieldRelative.vx, fieldRelative.vy, fieldRelative.omega, robotAngle);
    }

    public static ChassisVelocities fromRobotRelativeVelocities(
            double vx, double vy, double omega, Rotation2d robotAngle) {
        Translation2d rotated = new Translation2d(vx, vy).rotateBy(robotAngle);
        return new ChassisVelocities(rotated.getX(), rotated.getY(), omega);
    }

    public static ChassisVelocities fromRobotRelativeVelocities(
            ChassisVelocities robotRelative, Rotation2d robotAngle) {
        return fromRobotRelativeVelocities(robotRelative.vx, robotRelative.vy, robotRelative.omega, robotAngle);
    }

    @Override
    public String toString() {
        return String.format("ChassisVelocities(vx=%.4f, vy=%.4f, omega=%.4f)", vx, vy, omega);
    }
}
