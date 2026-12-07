package frc.swerve.estimator;

import com.ctre.phoenix6.hardware.CANcoder;
import com.ctre.phoenix6.hardware.Pigeon2;
import com.ctre.phoenix6.hardware.TalonFX;
import com.ctre.phoenix6.swerve.SwerveDrivetrain;
import com.ctre.phoenix6.swerve.SwerveDrivetrainConstants;
import com.ctre.phoenix6.swerve.SwerveModule;
import com.ctre.phoenix6.swerve.SwerveModuleConstants;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import org.wpilib.math.Matrix;
import org.wpilib.math.VecBuilder;
import org.wpilib.math.estimator.SwerveDrivePoseEstimator;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.geometry.Twist2d;
import org.wpilib.math.kinematics.ChassisVelocities;
import org.wpilib.math.kinematics.SwerveDriveKinematics;
import org.wpilib.math.kinematics.SwerveModulePosition;
import org.wpilib.math.kinematics.SwerveModuleVelocity;
import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N3;

/**
 * Standalone verification suite for the 2027 WPILib + CTRE Phoenix 6 learned swerve estimator.
 *
 * <p>Executed directly via {@code /usr/bin/java} by {@code tests/test_wpilib2027_dropin.py}. Prints
 * structured JSON-like metrics on stdout and exits non-zero on any assertion failure.
 */
public final class Wpilib2027VerificationMain {
    private Wpilib2027VerificationMain() {}

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            throw new IllegalArgumentException("Usage: Wpilib2027VerificationMain <deploy_dir>");
        }
        Path deployDir = Path.of(args[0]);
        RobotEstimatorConfig config = RobotEstimatorConfig.fromDeployDirectory(deployDir);
        NativeFloatEstimatorBackend backend = NativeFloatEstimatorBackend.fromDeployDirectory(deployDir);

        verifyGoldenParityAndBenchmark(deployDir, config, backend);
        verifyLearnedSwerveOdometryApi(deployDir, config);
        verifyDynamicVisionPoseEstimator(deployDir, config);
        verifyCtreHighRateCollectorAndCoupling(deployDir, config);

        System.out.println("ALL_JAVA_TESTS_PASSED");
    }

    // -------------------------------------------------------------------------
    // 1. 200-Tick Golden Parity vs PyTorch BoundUniversalEstimator (< 1e-5)
    // -------------------------------------------------------------------------
    @SuppressWarnings("unchecked")
    private static void verifyGoldenParityAndBenchmark(
            Path deployDir, RobotEstimatorConfig config, NativeFloatEstimatorBackend backend)
            throws Exception {
        String goldenStr = Files.readString(deployDir.resolve("golden_io.json"), StandardCharsets.UTF_8);
        Map<String, Object> golden =
                (Map<String, Object>) new RobotEstimatorConfig.MiniJsonParser(goldenStr).parseValue();

        List<Object> initPoseArr = (List<Object>) golden.get("initial_pose");
        Pose2d initPose = new Pose2d(
                num(initPoseArr.get(0)),
                num(initPoseArr.get(1)),
                Rotation2d.fromRadians(num(initPoseArr.get(2))));

        List<Object> inputs = (List<Object>) golden.get("inputs");
        List<Object> expectedX = (List<Object>) golden.get("expected_x");
        List<Object> expectedY = (List<Object>) golden.get("expected_y");
        List<Object> expectedPose = (List<Object>) golden.get("expected_pose");
        int ticks = inputs.size();
        assertTrue(ticks >= 200, "Expected at least 200 golden ticks, got " + ticks);

        SwerveModulePosition[] zeroMods = new SwerveModulePosition[] {
            new SwerveModulePosition(),
            new SwerveModulePosition(),
            new SwerveModulePosition(),
            new SwerveModulePosition()
        };
        LearnedSwerveOdometry odom = new LearnedSwerveOdometry(
                config.getKinematics(),
                initPose.getRotation(),
                zeroMods,
                initPose,
                config,
                backend);

        SensorSnapshot snap = new SensorSnapshot();
        ModuleCommandSnapshot cmd = new ModuleCommandSnapshot();
        float[] xActual = new float[config.getInDim()];
        float[] yActual = new float[EstimatorBackend.OUT_DIM];

        double maxXErr = 0.0;
        double maxVelErr = 0.0;
        double maxAllYErr = 0.0;
        double maxPoseErr = 0.0;

        for (int t = 0; t < ticks; t++) {
            Map<String, Object> inp = (Map<String, Object>) inputs.get(t);
            populateFromGoldenMap(inp, snap, cmd);
            Pose2d pose = odom.update(snap, cmd);
            odom.copyLastCanonicalInput(xActual);
            odom.copyLastRawOutput(yActual);

            List<Object> expX = (List<Object>) expectedX.get(t);
            for (int j = 0; j < xActual.length; j++) {
                maxXErr = Math.max(maxXErr, Math.abs(xActual[j] - (float) num(expX.get(j))));
            }
            List<Object> expY = (List<Object>) expectedY.get(t);
            for (int j = 0; j < 3; j++) {
                maxVelErr = Math.max(maxVelErr, Math.abs(yActual[j] - (float) num(expY.get(j))));
            }
            for (int j = 0; j < yActual.length; j++) {
                maxAllYErr = Math.max(maxAllYErr, Math.abs(yActual[j] - (float) num(expY.get(j))));
            }
            List<Object> expP = (List<Object>) expectedPose.get(t);
            maxPoseErr = Math.max(maxPoseErr, Math.abs(pose.getX() - num(expP.get(0))));
            maxPoseErr = Math.max(maxPoseErr, Math.abs(pose.getY() - num(expP.get(1))));
        }

        // Micro-benchmark steady-state step latency after HotSpot C2 warmup
        float[] hBench = new float[backend.getStateDim()];
        for (int w = 0; w < 150; w++) {
            backend.step(xActual, hBench, null, yActual, hBench);
        }
        long t0 = System.nanoTime();
        int benchIters = 200;
        for (int w = 0; w < benchIters; w++) {
            backend.step(xActual, hBench, null, yActual, hBench);
        }
        double avgStepMicros = ((System.nanoTime() - t0) / 1000.0) / benchIters;

        System.out.printf(
                "PARITY_METRICS ticks=%d max_x_err=%.3e max_vel_err=%.3e max_y_err=%.3e max_pose_err=%.3e step_us=%.1f%n",
                ticks, maxXErr, maxVelErr, maxAllYErr, maxPoseErr, avgStepMicros);

        assertTrue(maxXErr < 1e-5, "Canonicalizer max error exceeded 1e-5: " + maxXErr);
        assertTrue(maxVelErr < 1e-5, "Java GRU velocity max error exceeded 1e-5: " + maxVelErr);
        assertTrue(maxAllYErr < 1e-5, "Java GRU full output max error exceeded 1e-5: " + maxAllYErr);
        assertTrue(maxPoseErr < 1e-5, "Pose integration max error exceeded 1e-5: " + maxPoseErr);
    }

    // -------------------------------------------------------------------------
    // 2. Drop-in #1: LearnedSwerveOdometry 2-arg WPILib API & Resets
    // -------------------------------------------------------------------------
    private static void verifyLearnedSwerveOdometryApi(Path deployDir, RobotEstimatorConfig config)
            throws Exception {
        SwerveDriveKinematics kin = config.getKinematics();
        SwerveModulePosition[] mods = new SwerveModulePosition[] {
            new SwerveModulePosition(0.0, Rotation2d.kZero),
            new SwerveModulePosition(0.0, Rotation2d.kZero),
            new SwerveModulePosition(0.0, Rotation2d.kZero),
            new SwerveModulePosition(0.0, Rotation2d.kZero)
        };
        try (LearnedSwerveOdometry odom = new LearnedSwerveOdometry(
                kin, Rotation2d.fromDegrees(10.0), mods, new Pose2d(2.0, 3.0, Rotation2d.fromDegrees(90.0)), deployDir)) {
            double dt = 0.02;
            double speedMps = 2.0; // +2 m/s along robot +X (which points along field +Y since yaw = +90 deg)
            for (int k = 1; k <= 50; k++) {
                for (int i = 0; i < 4; i++) {
                    mods[i] = new SwerveModulePosition(k * speedMps * dt, Rotation2d.kZero);
                }
                odom.setCommandedVelocities(new ChassisVelocities(speedMps, 0.0, 0.0));
                odom.update(Rotation2d.fromDegrees(10.0), mods);
            }
            Pose2d after1s = odom.getPoseMeters();
            // Starting at (2, 3) facing +90 deg, driving +2 m/s forward for 1.0 s -> ~(2.0, 5.0)
            assertTrue(Math.abs(after1s.getX() - 2.0) < 0.08, "Unexpected X: " + after1s.getX());
            assertTrue(Math.abs(after1s.getY() - 5.0) < 0.12, "Unexpected Y: " + after1s.getY());
            assertTrue(Math.abs(after1s.getRotation().getDegrees() - 90.0) < 1e-4, "Unexpected yaw");

            ChassisVelocities estVel = odom.getEstimatedVelocities();
            assertTrue(Math.abs(estVel.vx - 2.0) < 0.15, "Unexpected estimated vx: " + estVel.vx);

            // Verify resetPose, resetTranslation, resetRotation
            odom.resetTranslation(new Translation2d(7.5, -1.25));
            assertTrue(Math.abs(odom.getPoseMeters().getX() - 7.5) < 1e-9, "resetTranslation X failed");
            assertTrue(Math.abs(odom.getPoseMeters().getY() - (-1.25)) < 1e-9, "resetTranslation Y failed");

            odom.resetRotation(Rotation2d.fromDegrees(-45.0));
            assertTrue(Math.abs(odom.getPoseMeters().getRotation().getDegrees() + 45.0) < 1e-6, "resetRotation failed");

            Pose2d targetReset = new Pose2d(1.0, 2.0, Rotation2d.fromDegrees(30.0));
            odom.resetPose(targetReset);
            assertTrue(odom.getPoseMeters().equals(targetReset), "resetPose failed");
        }
    }

    // -------------------------------------------------------------------------
    // 3. Drop-in #2: Dynamic-Covariance Latency-Compensated Vision Fusion
    // -------------------------------------------------------------------------
    private static void verifyDynamicVisionPoseEstimator(Path deployDir, RobotEstimatorConfig config)
            throws Exception {
        SwerveDriveKinematics kin = config.getKinematics();
        SwerveModulePosition[] modsInit = new SwerveModulePosition[] {
            new SwerveModulePosition(), new SwerveModulePosition(),
            new SwerveModulePosition(), new SwerveModulePosition()
        };
        Pose2d startPose = new Pose2d(1.0, 1.0, Rotation2d.kZero);
        Matrix<N3, N1> stateStds = VecBuilder.fill(0.02, 0.02, Math.toRadians(1.0));
        Matrix<N3, N1> visionStds = VecBuilder.fill(0.18, 0.18, Math.toRadians(10.0));

        // Compare classical WPILib static-covariance SwerveDrivePoseEstimator vs LearnedSwervePoseEstimator
        SwerveDrivePoseEstimator staticEst = new SwerveDrivePoseEstimator(
                kin, Rotation2d.kZero, modsInit, startPose, stateStds, visionStds);

        try (LearnedSwervePoseEstimator learnedEst = new LearnedSwervePoseEstimator(
                kin, Rotation2d.kZero, modsInit, startPose, stateStds, visionStds, deployDir)) {
            double dt = 0.02;
            Pose2d truePose = startPose;
            SensorSnapshot snap = new SensorSnapshot();
            ModuleCommandSnapshot cmd = new ModuleCommandSnapshot();
            double[] wheelDist = new double[4];
            double wheelR = config.getWheelRadiusMeters();
            double cr = config.getCoupleOverRatio();

            double cleanSigmaVy = 0.0;
            double slipSigmaVy = 0.0;
            Pose2d truePoseAtVisionCapture = null;
            double visionCaptureTime = 0.0;

            // Simulate 70 ticks (1.4 s):
            //  - Ticks 1..40: gentle clean +0.6 m/s cruise along +X
            //  - Ticks 41..65 (0.5 s): realistic BUMP / wall-slam collision (tilted chassis, asymmetric
            //    per-module wheel spin & scrub, high stator current, impact chatter)
            //  - Tick 67: Ground-truth AprilTag camera captures pose at t = 67 * 0.02 = 1.34 s
            //  - Ticks 66..70: Clean cruise resumes (+0.6 m/s along +X); camera frame arrives at tick 70 (60 ms latency!)
            double[] modMultipliers = new double[] {1.15, 0.82, 1.24, 0.78};
            double[] modAzOffsets = new double[] {-0.12, 0.18, -0.15, 0.21};
            for (int step = 1; step <= 70; step++) {
                double t = step * dt;
                boolean wallImpact = (step >= 41 && step <= 65);
                double cmdVx = wallImpact ? 3.8 : 0.6;
                double cmdVy = wallImpact ? 2.0 : 0.0;
                double trueVx = wallImpact ? 0.9 : cmdVx;
                double trueVy = wallImpact ? -0.8 : 0.0;

                truePose = truePose.exp(new Twist2d(trueVx * dt, trueVy * dt, 0.0));
                if (step == 67) {
                    truePoseAtVisionCapture = truePose;
                    visionCaptureTime = t;
                }

                double baseAz = Math.atan2(cmdVy, cmdVx);
                double baseVWheel = Math.hypot(cmdVx, cmdVy);

                SwerveModulePosition[] wpiMods = new SwerveModulePosition[4];
                for (int i = 0; i < 4; i++) {
                    double az = wallImpact ? (baseAz + modAzOffsets[i]) : 0.0;
                    double vWheel = wallImpact ? (baseVWheel * modMultipliers[i]) : trueVx;
                    double sVel = wallImpact ? (i % 2 == 0 ? 2.5 : -2.2) : 0.0;
                    wheelDist[i] += vWheel * dt;
                    wpiMods[i] = new SwerveModulePosition(wheelDist[i], Rotation2d.fromRadians(az));

                    snap.azimuthRad[i] = az;
                    snap.steerPosRad[i] = az;
                    snap.steerVelRadPerSec[i] = sVel;
                    snap.drivePosRad[i] = wheelDist[i] / wheelR + cr * az;
                    snap.driveVelRadPerSec[i] = vWheel / wheelR + cr * sVel;
                    snap.driveCurrentAmps[i] = wallImpact ? 82.0 : 3.5;
                    snap.steerCurrentAmps[i] = wallImpact ? 24.0 : 0.5;
                    cmd.cmdVxMetersPerSec[i] = cmdVx;
                    cmd.cmdVyMetersPerSec[i] = cmdVy;
                }
                snap.gyroYawRad = 0.0;
                snap.gyroRadPerSec[0] = wallImpact ? 0.35 * Math.sin(step) : 0.0;
                snap.gyroRadPerSec[1] = wallImpact ? -0.28 * Math.cos(step) : 0.0;
                snap.gyroRadPerSec[2] = 0.0;
                snap.gravityBody[0] = wallImpact ? 0.11 : 0.0;
                snap.gravityBody[1] = wallImpact ? -0.09 : 0.0;
                snap.gravityBody[2] = wallImpact ? -0.990 : -1.0;
                double ax = wallImpact ? (-9.5 * Math.cos(0.7 * step)) : 0.0;
                double ay = wallImpact ? (-11.5 * Math.sin(0.9 * step)) : 0.0;
                snap.accelMetersPerSec2[0] = ax;
                snap.accelMetersPerSec2[1] = ay;
                snap.accelMetersPerSec2[2] = wallImpact ? 7.8 : RobotEstimatorConfig.GRAVITY;
                snap.accelIncludesImuLeverArm = false;
                snap.imuDvCenterMetersPerSec[0] = ax * dt;
                snap.imuDvCenterMetersPerSec[1] = ay * dt;
                snap.imuPeakCenterMetersPerSec2 = wallImpact ? 18.5 : 0.05;
                snap.vBusVolts = wallImpact ? 10.9 : 12.4;

                staticEst.updateWithTime(t, Rotation2d.kZero, wpiMods);
                learnedEst.updateWithTime(t, snap, cmd);

                if (step == 35) {
                    cleanSigmaVy = learnedEst.getVelocityStdDevs()[1];
                }
                if (wallImpact) {
                    slipSigmaVy = Math.max(slipSigmaVy, learnedEst.getVelocityStdDevs()[1]);
                }
            }

            // Check sampleAt works before vision update
            Optional<Pose2d> sampledBefore = learnedEst.sampleAt(visionCaptureTime);
            assertTrue(sampledBefore.isPresent(), "sampleAt(visionCaptureTime) should be present");

            // Deliver latency-delayed AprilTag measurement captured 60 ms ago (at t = 1.34 s, current t = 1.40 s)!
            assertTrue(truePoseAtVisionCapture != null, "truePoseAtVisionCapture missing");
            staticEst.addVisionMeasurement(truePoseAtVisionCapture, visionCaptureTime, visionStds);
            learnedEst.addVisionMeasurement(truePoseAtVisionCapture, visionCaptureTime, visionStds);

            double staticErrAfterVis =
                    staticEst.getEstimatedPosition().getTranslation().minus(truePose.getTranslation()).getNorm();
            double learnedErrAfterVis =
                    learnedEst.getEstimatedPosition().getTranslation().minus(truePose.getTranslation()).getNorm();

            System.out.printf(
                    "VISION_FUSION clean_sigma_vy=%.4f slip_sigma_vy=%.4f static_err_m=%.4f learned_err_m=%.4f%n",
                    cleanSigmaVy, slipSigmaVy, staticErrAfterVis, learnedErrAfterVis);

            assertTrue(
                    slipSigmaVy > 2.0 * cleanSigmaVy,
                    "Expected GRU uncertainty to expand during wall slide: clean="
                            + cleanSigmaVy + ", slip=" + slipSigmaVy);
            assertTrue(
                    learnedErrAfterVis < staticErrAfterVis * 0.5,
                    "Expected LearnedSwervePoseEstimator to beat static-cov estimator by >2x after slip: learned="
                            + learnedErrAfterVis + " vs static=" + staticErrAfterVis);
            assertTrue(
                    learnedErrAfterVis < 0.15,
                    "Expected post-vision error < 0.15 m after latency replay, got " + learnedErrAfterVis);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Drop-in #3: CtreLearnedSwerveOdometry 1 kHz IMU + Lever Arm + Coupling
    // -------------------------------------------------------------------------
    @SuppressWarnings("unchecked")
    private static void verifyCtreHighRateCollectorAndCoupling(Path deployDir, RobotEstimatorConfig config)
            throws Exception {
        SwerveDrivetrainConstants dtConsts = new SwerveDrivetrainConstants()
                .withCANBusName("canivore")
                .withPigeon2Id(13);

        Translation2d[] locs = config.getModuleTranslations();
        SwerveModuleConstants<?, ?, ?>[] modConsts = new SwerveModuleConstants<?, ?, ?>[4];
        for (int i = 0; i < 4; i++) {
            modConsts[i] = new SwerveModuleConstants<>()
                    .withDriveMotorId(1 + i)
                    .withSteerMotorId(11 + i)
                    .withEncoderId(21 + i)
                    .withDriveMotorGearRatio(config.getDriveRatio())
                    .withSteerMotorGearRatio(config.getSteerRatio())
                    .withCouplingGearRatio(config.getCoupleRatio())
                    .withWheelRadius(config.getWheelRadiusMeters())
                    .withLocationX(locs[i].getX())
                    .withLocationY(locs[i].getY());
        }

        SwerveDrivetrain<TalonFX, TalonFX, CANcoder> drivetrain = new SwerveDrivetrain<>(dtConsts, modConsts);
        try (CtreLearnedSwerveOdometry ctreOdom =
                CtreLearnedSwerveOdometry.attachTo(drivetrain, deployDir, false)) {
            ctreOdom.setSyncAttachedDrivetrainPose(true);
            AtomicInteger telemetryCount = new AtomicInteger(0);
            ctreOdom.registerTelemetry(state -> telemetryCount.incrementAndGet());

            // Verify CAN FD update frequencies were configured accurately (1000 Hz accel, 250 Hz odom)
            Pigeon2 pigeon = drivetrain.getPigeon2();
            assertTrue(
                    Math.abs(pigeon.getAccelerationX().getUpdateFrequency() - 1000.0) < 1e-6,
                    "Pigeon accel X should be configured to 1000 Hz on CAN FD");
            assertTrue(
                    Math.abs(pigeon.getYaw().getUpdateFrequency() - 250.0) < 1e-6,
                    "Pigeon yaw should be configured to 250 Hz on CAN FD");
            assertTrue(
                    Math.abs(drivetrain.getModule(0).getDriveMotor().getPosition().getUpdateFrequency() - 250.0) < 1e-6,
                    "TalonFX position should be configured to 250 Hz on CAN FD");

            // Replay the first 60 ticks of golden_io.json THROUGH raw CTRE hardware units + 20 x 1 kHz IMU samples!
            String goldenStr = Files.readString(deployDir.resolve("golden_io.json"), StandardCharsets.UTF_8);
            Map<String, Object> golden =
                    (Map<String, Object>) new RobotEstimatorConfig.MiniJsonParser(goldenStr).parseValue();
            List<Object> initPoseArr = (List<Object>) golden.get("initial_pose");
            Pose2d initPose = new Pose2d(
                    num(initPoseArr.get(0)),
                    num(initPoseArr.get(1)),
                    Rotation2d.fromRadians(num(initPoseArr.get(2))));
            pigeon.getYaw().setSimValue(Math.toDegrees(num(initPoseArr.get(2))));
            ctreOdom.resetPose(initPose);

            List<Object> inputs = (List<Object>) golden.get("inputs");
            List<Object> expectedPose = (List<Object>) golden.get("expected_pose");
            double twoPi = 2.0 * Math.PI;
            double maxCtrePoseErr = 0.0;

            // Test exact lever-arm cancellation on 1 kHz IMU substeps with strong yaw acceleration!
            double imuRx = config.getImuOffsetMeters().getX();
            double imuRy = config.getImuOffsetMeters().getY();
            double imuRz = config.getImuOffsetMeters().getZ();
            double[] leverScratch = new double[3];
            boolean simHasPrevW = false;
            double simPrevWx = 0.0;
            double simPrevWy = 0.0;
            double simPrevWz = 0.0;
            double[] simAlphaLp = new double[3];

            for (int t = 0; t < 60; t++) {
                Map<String, Object> inp = (Map<String, Object>) inputs.get(t);
                List<Object> gyroList = (List<Object>) inp.get("gyro_rad_s");
                List<Object> gravList = (List<Object>) inp.get("gravity_b");
                List<Object> dvList = (List<Object>) inp.get("imu_dv_center_m_s");
                List<Object> accCenterList = (List<Object>) inp.get("accel_center_m_s2");
                double targetWx = num(gyroList.get(0));
                double targetWy = num(gyroList.get(1));
                double targetWz = num(gyroList.get(2));
                // Pigeon GravityVector = -projected_gravity_b
                double gvx = -num(gravList.get(0));
                double gvy = -num(gravList.get(1));
                double gvz = -num(gravList.get(2));

                double subDt = 0.001;
                double meanAxCenter = num(dvList.get(0)) / 0.02;
                double meanAyCenter = num(dvList.get(1)) / 0.02;
                double peakTarget = num(inp.get("imu_peak_center_m_s2"));
                double startWx = simHasPrevW ? simPrevWx : targetWx;
                double startWy = simHasPrevW ? simPrevWy : targetWy;
                double startWz = simHasPrevW ? simPrevWz : targetWz;

                // Synthesize 20 x 1 kHz IMU samples whose center accel integrates to exact imu_dv & imu_peak,
                // corrupted by exact 3D off-center IMU lever-arm kinematics (alpha x r + w x (w x r))!
                double meanMag = Math.hypot(meanAxCenter, meanAyCenter);
                double dirX = meanMag > 1e-9 ? (meanAxCenter / meanMag) : 1.0;
                double dirY = meanMag > 1e-9 ? (meanAyCenter / meanMag) : 0.0;
                double deltaMag = Math.max(0.0, peakTarget - meanMag);

                for (int s = 0; s < 20; s++) {
                    double frac = (s + 1) / 20.0;
                    double wx = startWx + (targetWx - startWx) * frac;
                    double wy = startWy + (targetWy - startWy) * frac;
                    double wz = startWz + (targetWz - startWz) * frac;
                    if (simHasPrevW) {
                        simAlphaLp[0] += 0.2 * (((wx - simPrevWx) / subDt) - simAlphaLp[0]);
                        simAlphaLp[1] += 0.2 * (((wy - simPrevWy) / subDt) - simAlphaLp[1]);
                        simAlphaLp[2] += 0.2 * (((wz - simPrevWz) / subDt) - simAlphaLp[2]);
                    }
                    simPrevWx = wx;
                    simPrevWy = wy;
                    simPrevWz = wz;
                    simHasPrevW = true;

                    // Zero-mean +/- impulse on substeps 0 and 1 so integrated dv == mean * 0.02 AND peak == peakTarget!
                    double pulse = (s == 0) ? deltaMag : ((s == 1) ? -deltaMag : 0.0);
                    double axC = meanAxCenter + pulse * dirX;
                    double ayC = meanAyCenter + pulse * dirY;

                    SwerveFeatureCanonicalizer.computeLeverArmAccel(
                            wx, wy, wz, simAlphaLp[0], simAlphaLp[1], simAlphaLp[2], imuRx, imuRy, imuRz, leverScratch);
                    double axG = gvx + (axC + leverScratch[0]) / RobotEstimatorConfig.GRAVITY;
                    double ayG = gvy + (ayC + leverScratch[1]) / RobotEstimatorConfig.GRAVITY;
                    double azG = gvz + leverScratch[2] / RobotEstimatorConfig.GRAVITY;
                    ctreOdom.ingestImuSample1kHz(
                            axG, ayG, azG,
                            gvx, gvy, gvz,
                            Math.toDegrees(wx), Math.toDegrees(wy), Math.toDegrees(wz),
                            subDt);
                }

                pigeon.getYaw().setSimValue(Math.toDegrees(num(inp.get("gyro_yaw_rad"))));
                pigeon.getAngularVelocityXDevice().setSimValue(Math.toDegrees(targetWx));
                pigeon.getAngularVelocityYDevice().setSimValue(Math.toDegrees(targetWy));
                pigeon.getAngularVelocityZDevice().setSimValue(Math.toDegrees(targetWz));
                pigeon.getGravityVectorX().setSimValue(gvx);
                pigeon.getGravityVectorY().setSimValue(gvy);
                pigeon.getGravityVectorZ().setSimValue(gvz);

                SwerveFeatureCanonicalizer.computeLeverArmAccel(
                        targetWx,
                        targetWy,
                        targetWz,
                        simAlphaLp[0],
                        simAlphaLp[1],
                        simAlphaLp[2],
                        imuRx,
                        imuRy,
                        imuRz,
                        leverScratch);
                pigeon.getAccelerationX().setSimValue(
                        (num(accCenterList.get(0)) + leverScratch[0]) / RobotEstimatorConfig.GRAVITY);
                pigeon.getAccelerationY().setSimValue(
                        (num(accCenterList.get(1)) + leverScratch[1]) / RobotEstimatorConfig.GRAVITY);
                pigeon.getAccelerationZ().setSimValue(
                        (num(accCenterList.get(2)) + leverScratch[2]) / RobotEstimatorConfig.GRAVITY);

                List<Object> azList = (List<Object>) inp.get("azimuth_rad");
                List<Object> dPosList = (List<Object>) inp.get("drive_pos_rad");
                List<Object> dVelList = (List<Object>) inp.get("drive_vel_rad_s");
                List<Object> sPosList = (List<Object>) inp.get("steer_pos_rad");
                List<Object> sVelList = (List<Object>) inp.get("steer_vel_rad_s");
                List<Object> dCurList = (List<Object>) inp.get("drive_current_a");
                List<Object> sCurList = (List<Object>) inp.get("steer_current_a");
                List<Object> cmdVxList = (List<Object>) inp.get("cmd_vx_m_s");
                List<Object> cmdVyList = (List<Object>) inp.get("cmd_vy_m_s");

                for (int i = 0; i < 4; i++) {
                    SwerveModule<TalonFX, TalonFX, CANcoder> mod = drivetrain.getModule(i);
                    mod.getEncoder().getPosition().setSimValue(num(azList.get(i)) / twoPi);
                    mod.getDriveMotor().getPosition().setSimValue(num(dPosList.get(i)) * config.getDriveRatio() / twoPi);
                    mod.getDriveMotor().getVelocity().setSimValue(num(dVelList.get(i)) * config.getDriveRatio() / twoPi);
                    mod.getDriveMotor().getTorqueCurrent().setSimValue(num(dCurList.get(i)));
                    mod.getDriveMotor().getSupplyVoltage().setSimValue(num(inp.get("v_bus_v")));
                    mod.getSteerMotor().getPosition().setSimValue(num(sPosList.get(i)) * config.getSteerRatio() / twoPi);
                    mod.getSteerMotor().getVelocity().setSimValue(num(sVelList.get(i)) * config.getSteerRatio() / twoPi);
                    mod.getSteerMotor().getTorqueCurrent().setSimValue(num(sCurList.get(i)));

                    double cvx = num(cmdVxList.get(i));
                    double cvy = num(cmdVyList.get(i));
                    mod.setSimTargetState(new SwerveModuleVelocity(Math.hypot(cvx, cvy), new Rotation2d(cvx, cvy)));
                }

                Pose2d p = ctreOdom.updateWithTime(num(inp.get("timestamp_s")));
                List<Object> expP = (List<Object>) expectedPose.get(t);
                double err = Math.hypot(p.getX() - num(expP.get(0)), p.getY() - num(expP.get(1)));
                maxCtrePoseErr = Math.max(maxCtrePoseErr, err);
            }

            assertTrue(telemetryCount.get() == 60, "Expected 60 telemetry callbacks, got " + telemetryCount.get());
            assertTrue(
                    drivetrain.getState().Pose.equals(ctreOdom.getPose()),
                    "setSyncAttachedDrivetrainPose should sync drivetrain state");

            // Also verify background 1 kHz collector thread starts, collects samples, and stops cleanly
            ctreOdom.startCollectorThread();
            Thread.sleep(25);
            ctreOdom.updateWithTime(1.22);
            assertTrue(
                    ctreOdom.getState().SuccessfulDaqs > 0,
                    "Background 1 kHz collector thread should record SuccessfulDaqs > 0");
            ctreOdom.stopCollectorThread();

            System.out.printf(
                    "CTRE_METRICS ticks=60 max_pose_err=%.3e daqs=%d%n",
                    maxCtrePoseErr, ctreOdom.getState().SuccessfulDaqs);
            assertTrue(maxCtrePoseErr < 1e-5, "CTRE adapter pose error exceeded 1e-5 m: " + maxCtrePoseErr);
        }
    }

    @SuppressWarnings("unchecked")
    private static void populateFromGoldenMap(
            Map<String, Object> inp, SensorSnapshot snap, ModuleCommandSnapshot cmd) {
        snap.gyroYawRad = num(inp.get("gyro_yaw_rad"));
        copyDoubleList((List<Object>) inp.get("azimuth_rad"), snap.azimuthRad);
        copyDoubleList((List<Object>) inp.get("drive_pos_rad"), snap.drivePosRad);
        copyDoubleList((List<Object>) inp.get("drive_vel_rad_s"), snap.driveVelRadPerSec);
        copyDoubleList((List<Object>) inp.get("steer_pos_rad"), snap.steerPosRad);
        copyDoubleList((List<Object>) inp.get("steer_vel_rad_s"), snap.steerVelRadPerSec);
        copyDoubleList((List<Object>) inp.get("gyro_rad_s"), snap.gyroRadPerSec);
        copyDoubleList((List<Object>) inp.get("gravity_b"), snap.gravityBody);
        copyDoubleList((List<Object>) inp.get("accel_raw_imu_m_s2"), snap.accelMetersPerSec2);
        copyDoubleList((List<Object>) inp.get("alpha_b_rad_s2"), snap.alphaBodyRadPerSec2);
        snap.accelIncludesImuLeverArm = true;
        snap.vBusVolts = num(inp.get("v_bus_v"));
        copyDoubleList((List<Object>) inp.get("imu_dv_center_m_s"), snap.imuDvCenterMetersPerSec);
        snap.imuPeakCenterMetersPerSec2 = num(inp.get("imu_peak_center_m_s2"));
        copyDoubleList((List<Object>) inp.get("drive_current_a"), snap.driveCurrentAmps);
        copyDoubleList((List<Object>) inp.get("steer_current_a"), snap.steerCurrentAmps);
        snap.coupledDriveSignals = true;

        copyDoubleList((List<Object>) inp.get("cmd_vx_m_s"), cmd.cmdVxMetersPerSec);
        copyDoubleList((List<Object>) inp.get("cmd_vy_m_s"), cmd.cmdVyMetersPerSec);
        copyDoubleList((List<Object>) inp.get("ff_norm"), cmd.feedforwardNorm);
    }

    private static void copyDoubleList(List<Object> src, double[] dst) {
        for (int i = 0; i < dst.length; i++) {
            dst[i] = num(src.get(i));
        }
    }

    private static double num(Object o) {
        return ((Number) o).doubleValue();
    }

    private static void assertTrue(boolean condition, String msg) {
        if (!condition) {
            throw new AssertionError("VERIFICATION FAILED: " + msg);
        }
    }
}
