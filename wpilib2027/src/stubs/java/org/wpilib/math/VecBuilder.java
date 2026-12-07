package org.wpilib.math;

import org.wpilib.math.numbers.N1;
import org.wpilib.math.numbers.N3;

/** 2027 WPILib column-vector factory. */
public final class VecBuilder {
    private VecBuilder() {}

    public static Matrix<N3, N1> fill(double n1, double n2, double n3) {
        return new Matrix<>(N3.instance, N1.instance, new double[] {n1, n2, n3});
    }
}
