package com.ctre.phoenix6.hardware;

import com.ctre.phoenix6.CANBus;
import com.ctre.phoenix6.StatusSignal;

/** CTRE Phoenix 6 Pigeon 2 6-axis IMU. */
public class Pigeon2 {
    private final int m_deviceId;
    private final StatusSignal<Double> m_yaw = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_wx = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_wy = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_wz = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_gx = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_gy = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_gz = new StatusSignal<>(1.0);
    private final StatusSignal<Double> m_ax = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_ay = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_az = new StatusSignal<>(1.0);

    public Pigeon2(int deviceId) {
        m_deviceId = deviceId;
    }

    public Pigeon2(int deviceId, String canbus) {
        m_deviceId = deviceId;
    }

    public Pigeon2(int deviceId, CANBus canbus) {
        m_deviceId = deviceId;
    }

    public int getDeviceID() {
        return m_deviceId;
    }

    /** Continuous yaw in degrees (CCW+). */
    public StatusSignal<Double> getYaw() {
        return m_yaw;
    }

    /** Device/body-frame X angular velocity in degrees per second. */
    public StatusSignal<Double> getAngularVelocityXDevice() {
        return m_wx;
    }

    /** Device/body-frame Y angular velocity in degrees per second. */
    public StatusSignal<Double> getAngularVelocityYDevice() {
        return m_wy;
    }

    /** Device/body-frame Z angular velocity in degrees per second. */
    public StatusSignal<Double> getAngularVelocityZDevice() {
        return m_wz;
    }

    /** Gravity vector X in g (+1g upright along Z). */
    public StatusSignal<Double> getGravityVectorX() {
        return m_gx;
    }

    /** Gravity vector Y in g (+1g upright along Z). */
    public StatusSignal<Double> getGravityVectorY() {
        return m_gy;
    }

    /** Gravity vector Z in g (+1g upright along Z). */
    public StatusSignal<Double> getGravityVectorZ() {
        return m_gz;
    }

    /** Proper acceleration X (including gravity) in g. */
    public StatusSignal<Double> getAccelerationX() {
        return m_ax;
    }

    /** Proper acceleration Y (including gravity) in g. */
    public StatusSignal<Double> getAccelerationY() {
        return m_ay;
    }

    /** Proper acceleration Z (including gravity) in g. */
    public StatusSignal<Double> getAccelerationZ() {
        return m_az;
    }
}
