package com.ctre.phoenix6.swerve;

/** CTRE Phoenix 6 global swerve drivetrain constants. */
public class SwerveDrivetrainConstants {
    public String CANBusName = "";
    public int Pigeon2Id = 0;

    public SwerveDrivetrainConstants withCANBusName(String name) {
        this.CANBusName = name;
        return this;
    }

    public SwerveDrivetrainConstants withPigeon2Id(int id) {
        this.Pigeon2Id = id;
        return this;
    }
}
