package org.wpilib.math.kinematics;

import java.util.Arrays;
import org.wpilib.math.geometry.Rotation2d;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.geometry.Twist2d;

/** 2027 WPILib swerve drive forward and inverse kinematics. */
public class SwerveDriveKinematics {
    private final Translation2d[] m_modules;

    public SwerveDriveKinematics(Translation2d... wheelsMeters) {
        if (wheelsMeters.length < 2) {
            throw new IllegalArgumentException("Swerve drivetrain requires at least 2 modules");
        }
        m_modules = Arrays.copyOf(wheelsMeters, wheelsMeters.length);
    }

    public Translation2d[] getModules() {
        return Arrays.copyOf(m_modules, m_modules.length);
    }

    public SwerveModuleVelocity[] toSwerveModuleVelocities(ChassisVelocities chassisVelocities) {
        SwerveModuleVelocity[] states = new SwerveModuleVelocity[m_modules.length];
        for (int i = 0; i < m_modules.length; i++) {
            double x = chassisVelocities.vx - chassisVelocities.omega * m_modules[i].getY();
            double y = chassisVelocities.vy + chassisVelocities.omega * m_modules[i].getX();
            double speed = Math.hypot(x, y);
            Rotation2d angle = speed > 1e-6 ? new Rotation2d(x, y) : Rotation2d.kZero;
            states[i] = new SwerveModuleVelocity(speed, angle);
        }
        return states;
    }

    public ChassisVelocities toChassisVelocities(SwerveModuleVelocity... moduleVelocities) {
        int n = m_modules.length;
        double xBar = 0.0;
        double yBar = 0.0;
        for (Translation2d m : m_modules) {
            xBar += m.getX();
            yBar += m.getY();
        }
        xBar /= n;
        yBar /= n;
        double r2 = 0.0;
        double numOmega = 0.0;
        double sumVx = 0.0;
        double sumVy = 0.0;
        for (int i = 0; i < n; i++) {
            double dx = m_modules[i].getX() - xBar;
            double dy = m_modules[i].getY() - yBar;
            r2 += dx * dx + dy * dy;
            double vx = moduleVelocities[i].velocity * moduleVelocities[i].angle.getCos();
            double vy = moduleVelocities[i].velocity * moduleVelocities[i].angle.getSin();
            sumVx += vx;
            sumVy += vy;
            numOmega += dx * vy - dy * vx;
        }
        double omega = numOmega / Math.max(r2, 1e-6);
        double vx = sumVx / n + yBar * omega;
        double vy = sumVy / n - xBar * omega;
        return new ChassisVelocities(vx, vy, omega);
    }

    public Twist2d toTwist2d(SwerveModulePosition[] start, SwerveModulePosition[] end) {
        SwerveModuleVelocity[] deltas = new SwerveModuleVelocity[m_modules.length];
        for (int i = 0; i < m_modules.length; i++) {
            deltas[i] = new SwerveModuleVelocity(end[i].distanceMeters - start[i].distanceMeters, end[i].angle);
        }
        ChassisVelocities sol = toChassisVelocities(deltas);
        return new Twist2d(sol.vx, sol.vy, sol.omega);
    }
}
