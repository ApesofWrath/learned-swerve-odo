package com.ctre.phoenix6.swerve;

import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.kinematics.SwerveModulePosition;
import org.wpilib.math.kinematics.SwerveModuleVelocity;

/** CTRE Phoenix 6 swerve module container. */
public class SwerveModule<DriveMotorT, SteerMotorT, EncoderT> {
    private final DriveMotorT m_driveMotor;
    private final SteerMotorT m_steerMotor;
    private final EncoderT m_encoder;
    private final SwerveModuleConstants<?, ?, ?> m_constants;
    private volatile SwerveModuleVelocity m_targetState = new SwerveModuleVelocity();
    private volatile SwerveModuleVelocity m_currentState = new SwerveModuleVelocity();
    private volatile SwerveModulePosition m_position = new SwerveModulePosition();

    public SwerveModule(
            DriveMotorT driveMotor,
            SteerMotorT steerMotor,
            EncoderT encoder,
            SwerveModuleConstants<?, ?, ?> constants) {
        m_driveMotor = driveMotor;
        m_steerMotor = steerMotor;
        m_encoder = encoder;
        m_constants = constants;
    }

    public DriveMotorT getDriveMotor() {
        return m_driveMotor;
    }

    public SteerMotorT getSteerMotor() {
        return m_steerMotor;
    }

    public EncoderT getEncoder() {
        return m_encoder;
    }

    public SwerveModuleConstants<?, ?, ?> getConstants() {
        return m_constants;
    }

    public SwerveModuleVelocity getTargetState() {
        return m_targetState;
    }

    public SwerveModuleVelocity getCurrentState() {
        return m_currentState;
    }

    public SwerveModulePosition getPosition(boolean refresh) {
        return m_position;
    }

    /** Simulation helper for setting commanded target state during tests. */
    public void setSimTargetState(SwerveModuleVelocity target) {
        m_targetState = target;
    }

    /** Simulation helper for setting current state & position during tests. */
    public void setSimStateAndPosition(SwerveModuleVelocity current, SwerveModulePosition position) {
        m_currentState = current;
        m_position = position;
    }
}
