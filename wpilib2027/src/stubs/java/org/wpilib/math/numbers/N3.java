package org.wpilib.math.numbers;

import org.wpilib.math.Nat;
import org.wpilib.math.Num;

/** Type-level dimension 3. */
public final class N3 extends Num implements Nat<N3> {
    public static final N3 instance = new N3();

    private N3() {}

    @Override
    public int getNum() {
        return 3;
    }
}
