package com.ctre.phoenix6.swerve;

import com.ctre.phoenix6.CANBus;
import com.ctre.phoenix6.hardware.CANcoder;
import com.ctre.phoenix6.hardware.Pigeon2;
import com.ctre.phoenix6.hardware.TalonFX;
import java.util.Arrays;
import java.util.Optional;
import java.util.function.Consumer;
import org.wpilib.math.Matrix;
import org.wpilib.math.geometry.Pose2d;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.kinematics.ChassisVelocities;
import org.wpilib.math.kinematics.SwerveDriveKinematics;
import org.wpilib.math.kinematics.SwerveModulePosition;
import org.wpilib.math.kinematics.SwerveModuleVelocity;
import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N3;

/** CTRE Phoenix 6 2027 SwerveDrivetrain base class. */
public class SwerveDrivetrain<DriveMotorT, SteerMotorT, EncoderT> implements AutoCloseable {

    /** Snapshot of the swerve drivetrain kinematic & odometry state. */
    public static class SwerveDriveState implements Cloneable {
        public Pose2d Pose = Pose2d.kZero;
        public ChassisVelocities Velocities = new ChassisVelocities();
        public SwerveModuleVelocity[] ModuleStates = new SwerveModuleVelocity[4];
        public SwerveModuleVelocity[] ModuleTargets = new SwerveModuleVelocity[4];
        public SwerveModulePosition[] ModulePositions = new SwerveModulePosition[4];
        public Rotation2d RawHeading = Rotation2d.kZero;
        public double Timestamp = 0.0;
        public double OdometryPeriod = 0.004;
        public int SuccessfulDaqs = 0;
        public int FailedDaqs = 0;

        public SwerveDriveState() {
            for (int i = 0; i < 4; i++) {
                ModuleStates[i] = new SwerveModuleVelocity();
                ModuleTargets[i] = new SwerveModuleVelocity();
                ModulePositions[i] = new SwerveModulePosition();
            }
        }

        @Override
        public SwerveDriveState clone() {
            SwerveDriveState copy = new SwerveDriveState();
            copy.Pose = Pose;
            copy.Velocities = new ChassisVelocities(Velocities.vx, Velocities.vy, Velocities.omega);
            copy.ModuleStates = Arrays.copyOf(ModuleStates, ModuleStates.length);
            copy.ModuleTargets = Arrays.copyOf(ModuleTargets, ModuleTargets.length);
            copy.ModulePositions = Arrays.copyOf(ModulePositions, ModulePositions.length);
            copy.RawHeading = RawHeading;
            copy.Timestamp = Timestamp;
            copy.OdometryPeriod = OdometryPeriod;
            copy.SuccessfulDaqs = SuccessfulDaqs;
            copy.FailedDaqs = FailedDaqs;
            return copy;
        }
    }

    private final CANBus m_canBus;
    private final Pigeon2 m_pigeon2;
    private final SwerveModule<DriveMotorT, SteerMotorT, EncoderT>[] m_modules;
    private final Translation2d[] m_moduleLocations;
    private final SwerveDriveKinematics m_kinematics;
    private volatile SwerveDriveState m_state = new SwerveDriveState();
    private Consumer<SwerveDriveState> m_telemetryFunction = null;

    @SuppressWarnings("unchecked")
    public SwerveDrivetrain(
            SwerveDrivetrainConstants drivetrainConstants,
            SwerveModuleConstants<?, ?, ?>... modules) {
        m_canBus = new CANBus(drivetrainConstants.CANBusName);
        m_pigeon2 = new Pigeon2(drivetrainConstants.Pigeon2Id, m_canBus);
        m_modules = (SwerveModule<DriveMotorT, SteerMotorT, EncoderT>[]) new SwerveModule<?, ?, ?>[modules.length];
        m_moduleLocations = new Translation2d[modules.length];
        for (int i = 0; i < modules.length; i++) {
            SwerveModuleConstants<?, ?, ?> c = modules[i];
            m_moduleLocations[i] = new Translation2d(c.LocationX, c.LocationY);
            DriveMotorT dm = (DriveMotorT) new TalonFX(c.DriveMotorId, m_canBus);
            SteerMotorT sm = (SteerMotorT) new TalonFX(c.SteerMotorId, m_canBus);
            EncoderT cc = (EncoderT) new CANcoder(c.EncoderId, m_canBus);
            m_modules[i] = new SwerveModule<>(dm, sm, cc, c);
        }
        m_kinematics = new SwerveDriveKinematics(m_moduleLocations);
    }

    public CANBus getCANBus() {
        return m_canBus;
    }

    public Pigeon2 getPigeon2() {
        return m_pigeon2;
    }

    public SwerveModule<DriveMotorT, SteerMotorT, EncoderT>[] getModules() {
        return m_modules;
    }

    public SwerveModule<DriveMotorT, SteerMotorT, EncoderT> getModule(int index) {
        return m_modules[index];
    }

    public Translation2d[] getModuleLocations() {
        return Arrays.copyOf(m_moduleLocations, m_moduleLocations.length);
    }

    public SwerveDriveKinematics getKinematics() {
        return m_kinematics;
    }

    public SwerveDriveState getState() {
        return m_state;
    }

    public void resetPose(Pose2d pose) {
        SwerveDriveState next = m_state.clone();
        next.Pose = pose;
        m_state = next;
    }

    public void seedFieldCentric() {
        resetPose(new Pose2d(m_state.Pose.getTranslation(), Rotation2d.kZero));
    }

    public void addVisionMeasurement(Pose2d visionRobotPoseMeters, double timestampSeconds) {}

    public void addVisionMeasurement(
            Pose2d visionRobotPoseMeters,
            double timestampSeconds,
            Matrix<N3, N1> visionMeasurementStdDevs) {}

    public void setVisionMeasurementStdDevs(Matrix<N3, N1> visionMeasurementStdDevs) {}

    public Optional<Pose2d> samplePoseAt(double timestampSeconds) {
        return Optional.of(m_state.Pose);
    }

    public void registerTelemetry(Consumer<SwerveDriveState> telemetryFunction) {
        m_telemetryFunction = telemetryFunction;
    }

    @Override
    public void close() {}
}
