package org.wpilib.math.numbers;

import org.wpilib.math.Nat;
import org.wpilib.math.Num;

/** Type-level dimension 1. */
public final class N1 extends Num implements Nat<N1> {
    public static final N1 instance = new N1();

    private N1() {}

    @Override
    public int getNum() {
        return 1;
    }
}
