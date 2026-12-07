package com.ctre.phoenix6;

/** CTRE Phoenix 6 typed StatusSignal. */
public class StatusSignal<T> extends BaseStatusSignal {
    public StatusSignal() {}

    public StatusSignal(double initialValue) {
        m_value = initialValue;
    }

    public StatusSignal<T> refresh() {
        return this;
    }

    /** Simulation helper for deterministic hardware-in-the-loop unit testing. */
    public void setSimValue(double value) {
        m_value = value;
    }
}
