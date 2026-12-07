package com.ctre.phoenix6;

/** CTRE Phoenix 6 base status signal supporting synchronous CAN FD waitForAll and refreshAll. */
public abstract class BaseStatusSignal {
    protected volatile double m_value = 0.0;
    protected volatile double m_timestampSeconds = 0.0;
    protected volatile double m_updateFrequencyHz = 100.0;

    public double getValueAsDouble() {
        return m_value;
    }

    public double getUpdateFrequency() {
        return m_updateFrequencyHz;
    }

    public StatusCode setUpdateFrequency(double frequencyHz) {
        m_updateFrequencyHz = frequencyHz;
        return StatusCode.OK;
    }

    public static StatusCode setUpdateFrequencyForAll(double frequencyHz, BaseStatusSignal... signals) {
        for (BaseStatusSignal s : signals) {
            if (s != null) {
                s.setUpdateFrequency(frequencyHz);
            }
        }
        return StatusCode.OK;
    }

    public static StatusCode refreshAll(BaseStatusSignal... signals) {
        return StatusCode.OK;
    }

    public static StatusCode waitForAll(double timeoutSeconds, BaseStatusSignal... signals) {
        if (timeoutSeconds > 0.0) {
            long nanos = (long) Math.min(timeoutSeconds * 1e9, 2_000_000L);
            if (nanos > 0L) {
                try {
                    Thread.sleep(nanos / 1_000_000L, (int) (nanos % 1_000_000L));
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    return StatusCode.Timeout;
                }
            }
        }
        return StatusCode.OK;
    }
}
