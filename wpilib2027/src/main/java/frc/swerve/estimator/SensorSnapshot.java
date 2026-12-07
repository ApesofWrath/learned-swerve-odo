package frc.swerve.estimator;

/**
 * Reusable zero-allocation sensor frame for 50 Hz learned swerve odometry updates.
 *
 * <p>Callers may populate fields directly or reuse a single instance across control ticks to avoid
 * heap allocations on SystemCore.
 */
public final class SensorSnapshot {
    /** Continuous or wrapped gyro yaw heading in radians (CCW+). */
    public double gyroYawRad = 0.0;

    /** Module steering angles [FL, FR, BL, BR] in radians [-pi, pi). */
    public final double[] azimuthRad = new double[4];

    /** Drive shaft positions [FL, FR, BL, BR] in wheel-equivalent radians (rotorRad / driveRatio). */
    public final double[] drivePosRad = new double[4];

    /** Drive shaft velocities [FL, FR, BL, BR] in wheel-equivalent rad/s (rotorRadPerSec / driveRatio). */
    public final double[] driveVelRadPerSec = new double[4];

    /** Unwrapped steer shaft positions [FL, FR, BL, BR] in azimuth radians (rotorRad / steerRatio). */
    public final double[] steerPosRad = new double[4];

    /** Steer angular velocities [FL, FR, BL, BR] in azimuth rad/s. */
    public final double[] steerVelRadPerSec = new double[4];

    /** Body-frame angular velocity [wx, wy, wz] in rad/s. */
    public final double[] gyroRadPerSec = new double[3];

    /** Projected downward gravity unit vector in body frame ({0, 0, -1} when upright on level carpet). */
    public final double[] gravityBody = new double[] {0.0, 0.0, -1.0};

    /**
     * Proper 3-axis accelerometer reading [ax, ay, az] in m/s^2 ({0, 0, +9.81} at rest upright). If
     * {@link #accelIncludesImuLeverArm} is true, off-center IMU lever-arm kinematics are subtracted
     * automatically during canonicalization.
     */
    public final double[] accelMetersPerSec2 = new double[] {0.0, 0.0, RobotEstimatorConfig.GRAVITY};

    /** Filtered body angular acceleration [alpha_x, alpha_y, alpha_z] in rad/s^2 (used if lever arm active). */
    public final double[] alphaBodyRadPerSec2 = new double[3];

    /** True when {@link #accelMetersPerSec2} is raw at the IMU mount and needs lever-arm subtraction. */
    public boolean accelIncludesImuLeverArm = false;

    /** Battery / bus voltage in Volts. */
    public double vBusVolts = 12.4;

    /** Integrated lever-arm-compensated body linear acceleration [dv_x, dv_y] over the tick in m/s. */
    public final double[] imuDvCenterMetersPerSec = new double[2];

    /** Peak horizontal lever-arm-compensated linear acceleration magnitude |a_xy| over the tick in m/s^2. */
    public double imuPeakCenterMetersPerSec2 = 0.0;

    /** Drive motor torque-producing stator currents [FL, FR, BL, BR] in Amps. */
    public final double[] driveCurrentAmps = new double[4];

    /** Steer motor torque-producing stator currents [FL, FR, BL, BR] in Amps. */
    public final double[] steerCurrentAmps = new double[4];

    /**
     * True when {@link #drivePosRad} and {@link #driveVelRadPerSec} come from raw TalonFX rotor
     * encoders (including bevel coupling {@code coupleRatio * steer}); false when already decoupled.
     */
    public boolean coupledDriveSignals = true;
}
