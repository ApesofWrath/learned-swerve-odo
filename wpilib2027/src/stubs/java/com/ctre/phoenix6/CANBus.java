package com.ctre.phoenix6;

/** CTRE Phoenix 6 CAN / CAN FD bus descriptor (SystemCore / CANivore). */
public class CANBus {
    private final String m_name;

    public CANBus() {
        this("");
    }

    public CANBus(String canbus) {
        m_name = canbus == null ? "" : canbus;
    }

    public String getName() {
        return m_name;
    }

    public boolean isNetworkFD() {
        return !m_name.equalsIgnoreCase("rio");
    }
}
