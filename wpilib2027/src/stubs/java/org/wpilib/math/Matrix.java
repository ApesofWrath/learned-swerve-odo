package org.wpilib.math;

import java.util.Arrays;

/** 2027 WPILib fixed-size dense matrix. */
public class Matrix<R extends Num, C extends Num> {
    private final int m_rows;
    private final int m_cols;
    private final double[] m_data;

    public Matrix(Nat<R> rows, Nat<C> cols) {
        m_rows = rows.getNum();
        m_cols = cols.getNum();
        m_data = new double[m_rows * m_cols];
    }

    public Matrix(Nat<R> rows, Nat<C> cols, double[] data) {
        m_rows = rows.getNum();
        m_cols = cols.getNum();
        if (data.length != m_rows * m_cols) {
            throw new IllegalArgumentException("Matrix data length mismatch");
        }
        m_data = Arrays.copyOf(data, data.length);
    }

    public int getNumRows() {
        return m_rows;
    }

    public int getNumCols() {
        return m_cols;
    }

    public double get(int row, int col) {
        return m_data[row * m_cols + col];
    }

    public void set(int row, int col, double value) {
        m_data[row * m_cols + col] = value;
    }

    public double[] getData() {
        return Arrays.copyOf(m_data, m_data.length);
    }
}
