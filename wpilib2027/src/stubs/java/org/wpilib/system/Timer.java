package org.wpilib.system;

/** 2027 WPILib monotonic high-resolution timer. */
public final class Timer {
    private static final long START_NANOS = System.nanoTime();

    private Timer() {}

    public static double getTimestamp() {
        return (System.nanoTime() - START_NANOS) * 1e-9;
    }

    public static double getFPGATimestamp() {
        return getTimestamp();
    }
}
