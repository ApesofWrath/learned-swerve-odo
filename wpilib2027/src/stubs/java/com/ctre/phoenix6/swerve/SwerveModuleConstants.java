package com.ctre.phoenix6.swerve;

/** CTRE Phoenix 6 per-module physical & electrical constants. */
public class SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> {
    public int DriveMotorId = 0;
    public int SteerMotorId = 0;
    public int EncoderId = 0;
    public double DriveMotorGearRatio = 1.0;
    public double SteerMotorGearRatio = 1.0;
    public double CouplingGearRatio = 0.0;
    public double WheelRadius = 0.0508;
    public double SlipCurrent = 80.0;
    public double SpeedAt12Volts = 5.0;
    public double LocationX = 0.0;
    public double LocationY = 0.0;
    public double EncoderOffset = 0.0;

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withDriveMotorId(int id) {
        this.DriveMotorId = id;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withSteerMotorId(int id) {
        this.SteerMotorId = id;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withEncoderId(int id) {
        this.EncoderId = id;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withDriveMotorGearRatio(double r) {
        this.DriveMotorGearRatio = r;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withSteerMotorGearRatio(double r) {
        this.SteerMotorGearRatio = r;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withCouplingGearRatio(double r) {
        this.CouplingGearRatio = r;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withWheelRadius(double rMeters) {
        this.WheelRadius = rMeters;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withSlipCurrent(double amps) {
        this.SlipCurrent = amps;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withSpeedAt12Volts(double mps) {
        this.SpeedAt12Volts = mps;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withLocationX(double xMeters) {
        this.LocationX = xMeters;
        return this;
    }

    public SwerveModuleConstants<DriveMotorConfigsT, SteerMotorConfigsT, EncoderConfigsT> withLocationY(double yMeters) {
        this.LocationY = yMeters;
        return this;
    }
}
