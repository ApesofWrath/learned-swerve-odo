package frc.swerve.estimator;

import java.util.Objects;
import org.wpilib.math.geometry.Translation3d;

/**
 * Zero-allocation physics canonicalizer converting raw swerve CAN / WPILib signals into the
 * 68-element input vector {@code x} and 16-element parameter vector {@code p} expected by {@code
 * UniversalEstimatorGRU} and {@code BoundUniversalEstimator}.
 *
 * <p>Exact port of {@code frc_swerve.estimator.model.canonicalize_sensors}, {@code
 * solve_swerve_fk_xy}, and {@code SwerveEnv._lever_arm_accel}. Allocates zero heap objects per tick.
 */
public final class SwerveFeatureCanonicalizer {
    public static final int UNIV_SENSOR_DIM = 56;
    public static final int ACTION_DIM = 12;
    public static final int UNIV_IN_DIM = UNIV_SENSOR_DIM + ACTION_DIM;

    public static final float STEER_VEL_SCALE = 0.1f;
    public static final float GYRO_SCALE = 0.25f;
    public static final float UNIV_VEL_SCALE = 5.0f;
    public static final float UNIV_DISCREP_SCALE = 2.0f;
    public static final float IMU_DV_SCALE = 0.5f;
    public static final float GRAVITY_F = 9.81f;

    private final RobotEstimatorConfig m_config;
    private final float m_xBar;
    private final float m_yBar;
    private final float[] m_dx = new float[4];
    private final float[] m_dy = new float[4];
    private final float m_invR2;
    private final float m_imuRx;
    private final float m_imuRy;
    private final float m_imuRz;
    private final float m_wheelR;
    private final float m_wheelRClamped;
    private final float m_coupleOverRatio;
    private final float m_driveForcePerAmp;
    private final float m_steerTorquePerAmp;
    private final float m_wheelNormalLoad;

    // Pre-allocated scratch for lever-arm subtraction (single-threaded per estimator instance)
    private final double[] m_leverScratch = new double[3];

    public SwerveFeatureCanonicalizer(RobotEstimatorConfig config) {
        m_config = Objects.requireNonNull(config, "config");
        float sumX = 0.0f;
        float sumY = 0.0f;
        for (int i = 0; i < 4; i++) {
            sumX += (float) config.moduleX(i);
            sumY += (float) config.moduleY(i);
        }
        m_xBar = 0.25f * sumX;
        m_yBar = 0.25f * sumY;
        float r2 = 0.0f;
        for (int i = 0; i < 4; i++) {
            m_dx[i] = (float) config.moduleX(i) - m_xBar;
            m_dy[i] = (float) config.moduleY(i) - m_yBar;
            r2 += m_dx[i] * m_dx[i] + m_dy[i] * m_dy[i];
        }
        m_invR2 = 1.0f / Math.max(r2, 1e-6f);

        Translation3d imu = config.getImuOffsetMeters();
        m_imuRx = (float) imu.getX();
        m_imuRy = (float) imu.getY();
        m_imuRz = (float) imu.getZ();

        m_wheelR = (float) config.getWheelRadiusMeters();
        m_wheelRClamped = Math.max(m_wheelR, 0.02f);
        m_coupleOverRatio = (float) config.getCoupleOverRatio();
        m_driveForcePerAmp = (float) config.getDriveForcePerAmpNewtons();
        m_steerTorquePerAmp = (float) config.getSteerTorquePerAmpNm();
        m_wheelNormalLoad = Math.max((float) config.getWheelNormalLoadNewtons(), 20.0f);
    }

    public RobotEstimatorConfig getConfig() {
        return m_config;
    }

    /** Copy the static 16-element robot conditioning vector {@code p} into {@code pOut}. */
    public void packRobotParams(float[] pOut) {
        m_config.copyRobotParamsInto(pOut);
    }

    /**
     * Compute off-center IMU lever-arm acceleration {@code alpha x r + omega x (omega x r)} in body
     * frame with zero allocations.
     */
    public static void computeLeverArmAccel(
            double wx,
            double wy,
            double wz,
            double ax,
            double ay,
            double az,
            double rx,
            double ry,
            double rz,
            double[] out3) {
        // omega x r
        double wrx = wy * rz - wz * ry;
        double wry = wz * rx - wx * rz;
        double wrz = wx * ry - wy * rx;
        // omega x (omega x r)
        double wwrx = wy * wrz - wz * wry;
        double wwry = wz * wrx - wx * wrz;
        double wwrz = wx * wry - wy * wrx;
        // alpha x r
        double arx = ay * rz - az * ry;
        double ary = az * rx - ax * rz;
        double arz = ax * ry - ay * rx;

        out3[0] = arx + wwrx;
        out3[1] = ary + wwry;
        out3[2] = arz + wwrz;
    }

    /**
     * Closed-form least-squares swerve forward kinematics {@code solve_swerve_fk_xy}, writing
     * {@code (vx, vy, omega)} into {@code out3}.
     */
    public void solveForwardKinematics(
            float vx0,
            float vx1,
            float vx2,
            float vx3,
            float vy0,
            float vy1,
            float vy2,
            float vy3,
            float[] out3) {
        float numOmega =
                (m_dx[0] * vy0 - m_dy[0] * vx0)
                        + (m_dx[1] * vy1 - m_dy[1] * vx1)
                        + (m_dx[2] * vy2 - m_dy[2] * vx2)
                        + (m_dx[3] * vy3 - m_dy[3] * vx3);
        float omega = numOmega * m_invR2;
        float vxMean = 0.25f * (vx0 + vx1 + vx2 + vx3);
        float vyMean = 0.25f * (vy0 + vy1 + vy2 + vy3);
        out3[0] = vxMean + m_yBar * omega;
        out3[1] = vyMean - m_xBar * omega;
        out3[2] = omega;
    }

    /**
     * Canonicalize raw pre-differenced sensor rates + optional commands directly into {@code xOut[68]}.
     * Zero heap allocations.
     */
    public void canonicalizeInto(
            double[] azimuthRad,
            double[] azDposRateRadPerSec,
            double[] steerVelRadPerSec,
            double[] steerDposRateRadPerSec,
            double[] driveVelRadPerSec,
            double[] driveDposRateRadPerSec,
            double[] gyroRadPerSec,
            double[] gravityBody,
            double[] accelMetersPerSec2,
            double[] alphaBodyRadPerSec2,
            boolean accelIncludesImuLeverArm,
            double vBusVolts,
            double[] imuDvCenterMetersPerSec,
            double imuPeakCenterMetersPerSec2,
            double[] driveCurrentAmps,
            double[] steerCurrentAmps,
            boolean coupledDriveSignals,
            ModuleCommandSnapshot commands,
            float[] xOut) {
        float cr = coupledDriveSignals ? m_coupleOverRatio : 0.0f;

        float sin0 = (float) Math.sin((float) azimuthRad[0]);
        float sin1 = (float) Math.sin((float) azimuthRad[1]);
        float sin2 = (float) Math.sin((float) azimuthRad[2]);
        float sin3 = (float) Math.sin((float) azimuthRad[3]);

        float cos0 = (float) Math.cos((float) azimuthRad[0]);
        float cos1 = (float) Math.cos((float) azimuthRad[1]);
        float cos2 = (float) Math.cos((float) azimuthRad[2]);
        float cos3 = (float) Math.cos((float) azimuthRad[3]);

        float sv0 = (float) steerVelRadPerSec[0];
        float sv1 = (float) steerVelRadPerSec[1];
        float sv2 = (float) steerVelRadPerSec[2];
        float sv3 = (float) steerVelRadPerSec[3];

        float sd0 = (float) steerDposRateRadPerSec[0];
        float sd1 = (float) steerDposRateRadPerSec[1];
        float sd2 = (float) steerDposRateRadPerSec[2];
        float sd3 = (float) steerDposRateRadPerSec[3];

        float vwInst0 = ((float) driveVelRadPerSec[0] - cr * sv0) * m_wheelR;
        float vwInst1 = ((float) driveVelRadPerSec[1] - cr * sv1) * m_wheelR;
        float vwInst2 = ((float) driveVelRadPerSec[2] - cr * sv2) * m_wheelR;
        float vwInst3 = ((float) driveVelRadPerSec[3] - cr * sv3) * m_wheelR;

        float vwAvg0 = ((float) driveDposRateRadPerSec[0] - cr * sd0) * m_wheelR;
        float vwAvg1 = ((float) driveDposRateRadPerSec[1] - cr * sd1) * m_wheelR;
        float vwAvg2 = ((float) driveDposRateRadPerSec[2] - cr * sd2) * m_wheelR;
        float vwAvg3 = ((float) driveDposRateRadPerSec[3] - cr * sd3) * m_wheelR;

        float vxm0 = vwAvg0 * cos0;
        float vxm1 = vwAvg1 * cos1;
        float vxm2 = vwAvg2 * cos2;
        float vxm3 = vwAvg3 * cos3;

        float vym0 = vwAvg0 * sin0;
        float vym1 = vwAvg1 * sin1;
        float vym2 = vwAvg2 * sin2;
        float vym3 = vwAvg3 * sin3;

        float numOmega =
                (m_dx[0] * vym0 - m_dy[0] * vxm0)
                        + (m_dx[1] * vym1 - m_dy[1] * vxm1)
                        + (m_dx[2] * vym2 - m_dy[2] * vxm2)
                        + (m_dx[3] * vym3 - m_dy[3] * vxm3);
        float omegaFk = numOmega * m_invR2;
        float vxOdo = 0.25f * (vxm0 + vxm1 + vxm2 + vxm3) + m_yBar * omegaFk;
        float vyOdo = 0.25f * (vym0 + vym1 + vym2 + vym3) - m_xBar * omegaFk;

        float gx = (float) gyroRadPerSec[0];
        float gy = (float) gyroRadPerSec[1];
        float gz = (float) gyroRadPerSec[2];

        // U_SIN [0..4], U_COS [4..8]
        xOut[0] = sin0;
        xOut[1] = sin1;
        xOut[2] = sin2;
        xOut[3] = sin3;
        xOut[4] = cos0;
        xOut[5] = cos1;
        xOut[6] = cos2;
        xOut[7] = cos3;

        // U_AZ_DPOS [8..12], U_STEER_VEL [12..16]
        xOut[8] = (float) azDposRateRadPerSec[0] * STEER_VEL_SCALE;
        xOut[9] = (float) azDposRateRadPerSec[1] * STEER_VEL_SCALE;
        xOut[10] = (float) azDposRateRadPerSec[2] * STEER_VEL_SCALE;
        xOut[11] = (float) azDposRateRadPerSec[3] * STEER_VEL_SCALE;

        xOut[12] = sv0 * STEER_VEL_SCALE;
        xOut[13] = sv1 * STEER_VEL_SCALE;
        xOut[14] = sv2 * STEER_VEL_SCALE;
        xOut[15] = sv3 * STEER_VEL_SCALE;

        // U_WHEEL_VEL [16..20], U_WHEEL_DPOS [20..24]
        float invVel = 1.0f / UNIV_VEL_SCALE;
        xOut[16] = vwInst0 * invVel;
        xOut[17] = vwInst1 * invVel;
        xOut[18] = vwInst2 * invVel;
        xOut[19] = vwInst3 * invVel;

        xOut[20] = vwAvg0 * invVel;
        xOut[21] = vwAvg1 * invVel;
        xOut[22] = vwAvg2 * invVel;
        xOut[23] = vwAvg3 * invVel;

        // U_ODO [24..27]
        xOut[24] = vxOdo * invVel;
        xOut[25] = vyOdo * invVel;
        xOut[26] = (omegaFk - gz) * GYRO_SCALE;

        // U_MOD_DISCREP [27..35]: [v_0x..v_3x, v_0y..v_3y] / 2.0
        float invDiscrep = 1.0f / UNIV_DISCREP_SCALE;
        xOut[27] = (vxm0 + gz * (float) m_config.moduleY(0) - vxOdo) * invDiscrep;
        xOut[28] = (vxm1 + gz * (float) m_config.moduleY(1) - vxOdo) * invDiscrep;
        xOut[29] = (vxm2 + gz * (float) m_config.moduleY(2) - vxOdo) * invDiscrep;
        xOut[30] = (vxm3 + gz * (float) m_config.moduleY(3) - vxOdo) * invDiscrep;

        xOut[31] = (vym0 - gz * (float) m_config.moduleX(0) - vyOdo) * invDiscrep;
        xOut[32] = (vym1 - gz * (float) m_config.moduleX(1) - vyOdo) * invDiscrep;
        xOut[33] = (vym2 - gz * (float) m_config.moduleX(2) - vyOdo) * invDiscrep;
        xOut[34] = (vym3 - gz * (float) m_config.moduleX(3) - vyOdo) * invDiscrep;

        // U_GYRO [35..38], U_GRAV [38..41]
        xOut[35] = gx * GYRO_SCALE;
        xOut[36] = gy * GYRO_SCALE;
        xOut[37] = gz * GYRO_SCALE;

        xOut[38] = (float) gravityBody[0];
        xOut[39] = (float) gravityBody[1];
        xOut[40] = (float) gravityBody[2];

        // U_ACCEL [41..44] (with optional off-center IMU lever-arm subtraction)
        double acx = accelMetersPerSec2[0];
        double acy = accelMetersPerSec2[1];
        double acz = accelMetersPerSec2[2];
        if (accelIncludesImuLeverArm) {
            double alpx = alphaBodyRadPerSec2 != null ? alphaBodyRadPerSec2[0] : 0.0;
            double alpy = alphaBodyRadPerSec2 != null ? alphaBodyRadPerSec2[1] : 0.0;
            double alpz = alphaBodyRadPerSec2 != null ? alphaBodyRadPerSec2[2] : 0.0;
            computeLeverArmAccel(
                    gyroRadPerSec[0],
                    gyroRadPerSec[1],
                    gyroRadPerSec[2],
                    alpx,
                    alpy,
                    alpz,
                    m_imuRx,
                    m_imuRy,
                    m_imuRz,
                    m_leverScratch);
            acx -= m_leverScratch[0];
            acy -= m_leverScratch[1];
            acz -= m_leverScratch[2];
        }
        xOut[41] = (float) acx / GRAVITY_F;
        xOut[42] = (float) acy / GRAVITY_F;
        xOut[43] = (float) acz / GRAVITY_F;

        // U_VBUS [44], U_IMU_DV [45..47], U_IMU_PEAK [47]
        xOut[44] = ((float) vBusVolts - 12.0f) * 0.5f;
        xOut[45] = (float) imuDvCenterMetersPerSec[0] / IMU_DV_SCALE;
        xOut[46] = (float) imuDvCenterMetersPerSec[1] / IMU_DV_SCALE;
        xOut[47] = (float) imuPeakCenterMetersPerSec2 / 20.0f;

        // U_DRIVE_FORCE [48..52], U_STEER_EFFORT [52..56]
        float invLoad = 1.0f / m_wheelNormalLoad;
        float steerScale = 0.2f / (m_wheelNormalLoad * m_wheelRClamped);
        for (int i = 0; i < 4; i++) {
            xOut[48 + i] = ((float) driveCurrentAmps[i] * m_driveForcePerAmp) * invLoad;
            xOut[52 + i] = ((float) steerCurrentAmps[i] * m_steerTorquePerAmp) * steerScale;
        }

        // Actions [56..68]: [cmd_vx/5 (4), cmd_vy/5 (4), ff (4)]
        if (commands != null) {
            for (int i = 0; i < 4; i++) {
                xOut[56 + i] = (float) commands.cmdVxMetersPerSec[i] * invVel;
                xOut[60 + i] = (float) commands.cmdVyMetersPerSec[i] * invVel;
                xOut[64 + i] = (float) commands.feedforwardNorm[i];
            }
        } else {
            xOut[56] = vxm0 * invVel;
            xOut[57] = vxm1 * invVel;
            xOut[58] = vxm2 * invVel;
            xOut[59] = vxm3 * invVel;
            xOut[60] = vym0 * invVel;
            xOut[61] = vym1 * invVel;
            xOut[62] = vym2 * invVel;
            xOut[63] = vym3 * invVel;
            xOut[64] = 0.0f;
            xOut[65] = 0.0f;
            xOut[66] = 0.0f;
            xOut[67] = 0.0f;
        }
    }
}
