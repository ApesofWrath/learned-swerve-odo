package com.ctre.phoenix6.hardware;

import com.ctre.phoenix6.CANBus;
import com.ctre.phoenix6.StatusSignal;

/** CTRE Phoenix 6 TalonFX brushless motor controller (Kraken X60 / X44 / Falcon 500). */
public class TalonFX {
    private final int m_deviceId;
    private final String m_canbus;
    private final StatusSignal<Double> m_position = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_velocity = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_torqueCurrent = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_statorCurrent = new StatusSignal<>(0.0);
    private final StatusSignal<Double> m_supplyVoltage = new StatusSignal<>(12.4);

    public TalonFX(int deviceId) {
        this(deviceId, "");
    }

    public TalonFX(int deviceId, String canbus) {
        m_deviceId = deviceId;
        m_canbus = canbus;
    }

    public TalonFX(int deviceId, CANBus canbus) {
        this(deviceId, canbus.getName());
    }

    public int getDeviceID() {
        return m_deviceId;
    }

    public String getNetwork() {
        return m_canbus;
    }

    /** Rotor position in rotations. */
    public StatusSignal<Double> getPosition() {
        return m_position;
    }

    /** Rotor velocity in rotations per second. */
    public StatusSignal<Double> getVelocity() {
        return m_velocity;
    }

    /** FOC torque-producing current in Amps. */
    public StatusSignal<Double> getTorqueCurrent() {
        return m_torqueCurrent;
    }

    /** Stator current magnitude in Amps. */
    public StatusSignal<Double> getStatorCurrent() {
        return m_statorCurrent;
    }

    /** Bus supply voltage in Volts. */
    public StatusSignal<Double> getSupplyVoltage() {
        return m_supplyVoltage;
    }
}
