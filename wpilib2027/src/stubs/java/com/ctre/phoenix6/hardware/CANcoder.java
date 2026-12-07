package com.ctre.phoenix6.hardware;

import com.ctre.phoenix6.CANBus;
import com.ctre.phoenix6.StatusSignal;

/** CTRE Phoenix 6 CANcoder absolute magnetic rotary sensor. */
public class CANcoder {
    private final int m_deviceId;
    private final StatusSignal<Double> m_position = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_absPosition = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_velocity = new StatusSignal<>(0.0);

    public CANcoder(int deviceId) {
        m_deviceId = deviceId;
    }

    public CANcoder(int deviceId, String canbus) {
        m_deviceId = deviceId;
    }

    public CANcoder(int deviceId, CANBus canbus) {
        m_deviceId = deviceId;
    }

    public int getDeviceID() {
        return m_deviceId;
    }

    /** Mechanism position in rotations. */
    public StatusSignal<Double> getPosition() {
        return m_position;
    }

    /** Absolute position in rotations [-0.5, 0.5). */
    public StatusSignal<Double> getAbsolutePosition() {
        return m_absPosition;
    }

    /** Angular velocity in rotations per second. */
    public StatusSignal<Double> getVelocity() {
        return m_velocity;
    }
}
