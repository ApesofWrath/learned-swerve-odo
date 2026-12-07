package frc.swerve.estimator;

import org.wpilib.math.kinematics.ChassisVelocities;
import org.wpilib.math.kinematics.SwerveDriveKinematics;
import org.wpilib.math.kinematics.SwerveModuleVelocity;

/**
 * Reusable zero-allocation container for commanded module linear velocities and optional feedforward.
 */
public final class ModuleCommandSnapshot {
    /** Commanded linear wheel velocity along robot +X [FL, FR, BL, BR] in m/s. */
    public final double[] cmdVxMetersPerSec = new double[4];

    /** Commanded linear wheel velocity along robot +Y [FL, FR, BL, BR] in m/s. */
    public final double[] cmdVyMetersPerSec = new double[4];

    /** Optional normalized drive torque/voltage feedforward [-1, 1] per module (0 for standard PID). */
    public final double[] feedforwardNorm = new double[4];

    /** Populate in-place from 4 WPILib {@link SwerveModuleVelocity} setpoints (zero heap allocations). */
    public ModuleCommandSnapshot setFromModuleVelocities(SwerveModuleVelocity[] states) {
        for (int i = 0; i < 4; i++) {
            double v = states[i].velocity;
            cmdVxMetersPerSec[i] = v * states[i].angle.getCos();
            cmdVyMetersPerSec[i] = v * states[i].angle.getSin();
            feedforwardNorm[i] = 0.0;
        }
        return this;
    }

    /** Populate in-place from robot-relative {@link ChassisVelocities} and kinematics. */
    public ModuleCommandSnapshot setFromChassisVelocities(
            ChassisVelocities speeds, SwerveDriveKinematics kinematics) {
        return setFromModuleVelocities(kinematics.toSwerveModuleVelocities(speeds));
    }

    /** Factory helper building a snapshot from 4 {@link SwerveModuleVelocity} targets. */
    public static ModuleCommandSnapshot fromModuleVelocities(SwerveModuleVelocity[] states) {
        return new ModuleCommandSnapshot().setFromModuleVelocities(states);
    }
}
