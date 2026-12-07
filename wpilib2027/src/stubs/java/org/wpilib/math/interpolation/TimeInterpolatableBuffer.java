package org.wpilib.math.interpolation;

import java.util.NavigableMap;
import java.util.Optional;
import java.util.TreeMap;
import java.util.function.BiFunction;
import org.wpilib.math.geometry.Pose2d;

/** 2027 WPILib time-indexed ring buffer with interpolation. */
public class TimeInterpolatableBuffer<T> {
    private final double m_historySize;
    private final BiFunction<T, T, BiFunction<Double, Void, T>> m_interpolator;
    private final NavigableMap<Double, T> m_pastSnapshots = new TreeMap<>();

    @FunctionalInterface
    public interface Interpolator<T> {
        T interpolate(T startValue, T endValue, double t);
    }

    private final Interpolator<T> m_lerp;

    private TimeInterpolatableBuffer(Interpolator<T> interpolateFunction, double historySizeSeconds) {
        m_historySize = historySizeSeconds;
        m_lerp = interpolateFunction;
        m_interpolator = null;
    }

    public static <T> TimeInterpolatableBuffer<T> createBuffer(
            Interpolator<T> interpolateFunction, double historySizeSeconds) {
        return new TimeInterpolatableBuffer<>(interpolateFunction, historySizeSeconds);
    }

    public static TimeInterpolatableBuffer<Pose2d> createBuffer(double historySizeSeconds) {
        return new TimeInterpolatableBuffer<>(Pose2d::interpolate, historySizeSeconds);
    }

    public void addSample(double timeSeconds, T sample) {
        cleanUp(timeSeconds);
        m_pastSnapshots.put(timeSeconds, sample);
    }

    private void cleanUp(double time) {
        while (!m_pastSnapshots.isEmpty()) {
            var entry = m_pastSnapshots.firstEntry();
            if (time - entry.getKey() >= m_historySize) {
                m_pastSnapshots.pollFirstEntry();
            } else {
                return;
            }
        }
    }

    public void clear() {
        m_pastSnapshots.clear();
    }

    public Optional<T> getSample(double timeSeconds) {
        if (m_pastSnapshots.isEmpty()) {
            return Optional.empty();
        }
        var exact = m_pastSnapshots.get(timeSeconds);
        if (exact != null) {
            return Optional.of(exact);
        }
        var topBound = m_pastSnapshots.ceilingEntry(timeSeconds);
        var bottomBound = m_pastSnapshots.floorEntry(timeSeconds);
        if (topBound == null && bottomBound == null) {
            return Optional.empty();
        }
        if (topBound == null) {
            return Optional.of(bottomBound.getValue());
        }
        if (bottomBound == null) {
            return Optional.of(topBound.getValue());
        }
        double t = (timeSeconds - bottomBound.getKey()) / (topBound.getKey() - bottomBound.getKey());
        return Optional.of(m_lerp.interpolate(bottomBound.getValue(), topBound.getValue(), t));
    }

    public NavigableMap<Double, T> getInternalBuffer() {
        return m_pastSnapshots;
    }
}
