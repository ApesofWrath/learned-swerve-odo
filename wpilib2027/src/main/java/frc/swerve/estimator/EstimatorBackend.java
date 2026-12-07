package frc.swerve.estimator;

/**
 * Inference backend interface for one 50 Hz step of {@code UniversalEstimatorGRU} or {@code
 * BoundUniversalEstimator}.
 *
 * <p>Implementations pre-allocate all internal working memory so {@link #step} performs zero heap
 * allocations on the real-time robot thread.
 */
public interface EstimatorBackend extends AutoCloseable {
    int OUT_DIM = 10;

    /** Input feature dimension (68 for universal / bound-universal models). */
    int getInputDim();

    /** Recurrent hidden + complementary filter state dimension (e.g. 1026 for 512x2 + CF). */
    int getStateDim();

    /** True if the underlying graph expects the 16-element robot parameter tensor {@code p}. */
    default boolean requiresRobotParams() {
        return false;
    }

    /**
     * Execute one recurrent estimator tick in-place.
     *
     * @param x canonicalized input vector {@code [inDim]}
     * @param hIn incoming hidden state {@code [stateDim]}
     * @param pOrNull static robot conditioning vector {@code [16]} (ignored by bound 2-input models)
     * @param yOut output buffer {@code [10]}: {@code [vx, vy, omega, logvar_vx, logvar_vy, logvar_w,
     *     slip_logit_fl..br]}
     * @param hOut outgoing hidden state {@code [stateDim]} (may alias {@code hIn})
     */
    void step(float[] x, float[] hIn, float[] pOrNull, float[] yOut, float[] hOut);

    @Override
    default void close() {}
}
