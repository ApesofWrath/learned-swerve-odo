package frc.swerve.estimator;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Zero-JNI pure-Java float32 inference engine for {@code BoundUniversalEstimator} (and legacy
 * {@code EstimatorGRU}) exported via {@code export_wpilib2027.py} ({@code estimator.bin}).
 *
 * <p>Stores all GRU and MLP weight matrices in flat contiguous row-major {@code float[]} arrays so
 * HotSpot C2 JIT auto-vectorizes the inner dot products into ARM64 NEON / x86 AVX2 FMA loops with
 * zero GC pressure per 20 ms tick.
 */
public final class NativeFloatEstimatorBackend implements EstimatorBackend {
    private static final String MAGIC_PREFIX = "SWEST27\0";

    private final int m_modelKind;
    private final int m_inDim;
    private final int m_hiddenDim;
    private final int m_numLayers;
    private final int m_stateDim;
    private final boolean m_useCf;
    private final float m_dt;
    private final float m_cfAlpha;
    private final float m_cfThresh;

    private final float[] m_inMean;
    private final float[] m_inStd;
    private final float[] m_outScale;
    private final float[] m_totalLogvarOffset;

    // Legacy EstimatorGRU fields (only populated when m_modelKind == 2)
    private final float m_legacyWheelR;
    private final float m_legacyMaxWheelVel;
    private final float m_legacyCoupleOverRatio;
    private final float[] m_legacyFkPinv;

    // GRU cells
    private final int[] m_gruInDims;
    private final float[][] m_gruWeightIh;
    private final float[][] m_gruWeightHh;
    private final float[][] m_gruBiasIh;
    private final float[][] m_gruBiasHh;

    // Head Linear + ELU layers
    private final int[] m_headInDims;
    private final int[] m_headOutDims;
    private final float[][] m_headWeights;
    private final float[][] m_headBiases;

    // Pre-allocated zero-GC scratch buffers
    private final float[] m_xn;
    private final float[] m_gi;
    private final float[] m_gh;
    private final float[] m_hLayerScratch;
    private final float[] m_headBufA;
    private final float[] m_headBufB;
    private final float[] m_odoScratch = new float[3];

    private NativeFloatEstimatorBackend(ByteBuffer buf) {
        byte[] magic = new byte[8];
        buf.get(magic);
        String magicStr = new String(magic, StandardCharsets.ISO_8859_1);
        if (!MAGIC_PREFIX.equals(magicStr)) {
            throw new IllegalArgumentException("Invalid estimator.bin magic header");
        }
        int version = buf.getInt();
        if (version != 1) {
            throw new IllegalArgumentException("Unsupported estimator.bin version: " + version);
        }
        m_modelKind = buf.getInt();
        m_inDim = buf.getInt();
        m_hiddenDim = buf.getInt();
        m_numLayers = buf.getInt();
        m_stateDim = buf.getInt();
        int paramDim = buf.getInt();
        int condDim = buf.getInt();
        int gruCondDim = buf.getInt();
        if (paramDim != 0 || condDim != 0 || gruCondDim != 0) {
            throw new IllegalArgumentException("NativeFloatEstimatorBackend expects a bound 2-input estimator.bin");
        }
        m_useCf = buf.getInt() != 0;
        int numHeadLinears = buf.getInt();
        m_dt = buf.getFloat();
        m_cfAlpha = buf.getFloat();
        m_cfThresh = buf.getFloat();

        m_inMean = readFloats(buf, m_inDim);
        m_inStd = readFloats(buf, m_inDim);
        m_outScale = readFloats(buf, 3);
        m_totalLogvarOffset = readFloats(buf, 3);

        if (m_modelKind == 2) {
            m_legacyWheelR = buf.getFloat();
            m_legacyMaxWheelVel = buf.getFloat();
            m_legacyCoupleOverRatio = buf.getFloat();
            m_legacyFkPinv = readFloats(buf, 24);
        } else {
            m_legacyWheelR = 0.0f;
            m_legacyMaxWheelVel = 0.0f;
            m_legacyCoupleOverRatio = 0.0f;
            m_legacyFkPinv = null;
        }

        m_gruInDims = new int[m_numLayers];
        m_gruWeightIh = new float[m_numLayers][];
        m_gruWeightHh = new float[m_numLayers][];
        m_gruBiasIh = new float[m_numLayers][];
        m_gruBiasHh = new float[m_numLayers][];

        for (int l = 0; l < m_numLayers; l++) {
            int cIn = buf.getInt();
            int cH = buf.getInt();
            if (cH != m_hiddenDim) {
                throw new IllegalArgumentException("GRU hidden_dim mismatch in layer " + l);
            }
            m_gruInDims[l] = cIn;
            m_gruWeightIh[l] = readFloats(buf, 3 * cH * cIn);
            m_gruWeightHh[l] = readFloats(buf, 3 * cH * cH);
            m_gruBiasIh[l] = readFloats(buf, 3 * cH);
            m_gruBiasHh[l] = readFloats(buf, 3 * cH);
        }

        m_headInDims = new int[numHeadLinears];
        m_headOutDims = new int[numHeadLinears];
        m_headWeights = new float[numHeadLinears][];
        m_headBiases = new float[numHeadLinears][];
        int maxHeadDim = m_hiddenDim + m_inDim + (m_useCf ? 4 : 0);
        for (int k = 0; k < numHeadLinears; k++) {
            int lIn = buf.getInt();
            int lOut = buf.getInt();
            m_headInDims[k] = lIn;
            m_headOutDims[k] = lOut;
            m_headWeights[k] = readFloats(buf, lOut * lIn);
            m_headBiases[k] = readFloats(buf, lOut);
            maxHeadDim = Math.max(maxHeadDim, Math.max(lIn, lOut));
        }

        m_xn = new float[m_inDim];
        m_gi = new float[3 * m_hiddenDim];
        m_gh = new float[3 * m_hiddenDim];
        m_hLayerScratch = new float[m_numLayers * m_hiddenDim];
        m_headBufA = new float[maxHeadDim];
        m_headBufB = new float[maxHeadDim];
    }

    public static NativeFloatEstimatorBackend fromFile(Path binPath) throws IOException {
        byte[] raw = Files.readAllBytes(binPath);
        ByteBuffer buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        return new NativeFloatEstimatorBackend(buf);
    }

    public static NativeFloatEstimatorBackend fromDeployDirectory(Path deployDir) throws IOException {
        return fromFile(deployDir.resolve("estimator.bin"));
    }

    private static float[] readFloats(ByteBuffer buf, int count) {
        float[] out = new float[count];
        buf.asFloatBuffer().get(out);
        buf.position(buf.position() + count * Float.BYTES);
        return out;
    }

    @Override
    public int getInputDim() {
        return m_inDim;
    }

    @Override
    public int getStateDim() {
        return m_stateDim;
    }

    @Override
    public void step(float[] x, float[] hIn, float[] pOrNull, float[] yOut, float[] hOut) {
        final int inDim = m_inDim;
        final int H = m_hiddenDim;
        final int L = m_numLayers;

        // 1. Normalize input
        for (int i = 0; i < inDim; i++) {
            m_xn[i] = (x[i] - m_inMean[i]) / m_inStd[i];
        }

        // 2. Classical consensus odometry from x
        computeOdometry(x, m_odoScratch);
        final float odoVx = m_odoScratch[0];
        final float odoVy = m_odoScratch[1];
        final float odoWz = m_odoScratch[2];

        // 3. Multi-layer GRUCell stack
        float[] layerInput = m_xn;
        for (int l = 0; l < L; l++) {
            final int cIn = m_gruInDims[l];
            final int hOffset = l * H;
            matVecAddBias(m_gruWeightIh[l], layerInput, m_gruBiasIh[l], 3 * H, cIn, m_gi);
            matVecAddBiasSlice(m_gruWeightHh[l], hIn, hOffset, m_gruBiasHh[l], 3 * H, H, m_gh);

            for (int j = 0; j < H; j++) {
                float r = sigmoid(m_gi[j] + m_gh[j]);
                float z = sigmoid(m_gi[H + j] + m_gh[H + j]);
                float n = (float) Math.tanh(m_gi[2 * H + j] + r * m_gh[2 * H + j]);
                m_hLayerScratch[hOffset + j] = (1.0f - z) * n + z * hIn[hOffset + j];
            }
            // Copy layer output into headBufA[0..H-1] when advancing to upper layer
            if (l < L - 1) {
                System.arraycopy(m_hLayerScratch, hOffset, m_headBufA, 0, H);
                layerInput = m_headBufA;
            }
        }

        // 4. Complementary filter + head input assembly
        final int topOffset = (L - 1) * H;
        System.arraycopy(m_hLayerScratch, topOffset, m_headBufA, 0, H);
        System.arraycopy(m_xn, 0, m_headBufA, H, inDim);

        float baseVx;
        float baseVy;
        float vCfX = 0.0f;
        float vCfY = 0.0f;
        if (m_useCf) {
            float vPrevX = hIn[L * H];
            float vPrevY = hIn[L * H + 1];
            float dvX;
            float dvY;
            float wZ;
            if (m_modelKind == 2) {
                dvX = x[30] * SwerveFeatureCanonicalizer.IMU_DV_SCALE;
                dvY = x[31] * SwerveFeatureCanonicalizer.IMU_DV_SCALE;
                wZ = x[22] / SwerveFeatureCanonicalizer.GYRO_SCALE;
            } else {
                dvX = x[45] * SwerveFeatureCanonicalizer.IMU_DV_SCALE;
                dvY = x[46] * SwerveFeatureCanonicalizer.IMU_DV_SCALE;
                wZ = x[37] / SwerveFeatureCanonicalizer.GYRO_SCALE;
            }
            float rotX = -wZ * vPrevY * m_dt;
            float rotY = wZ * vPrevX * m_dt;
            float vPredX = vPrevX + dvX - rotX;
            float vPredY = vPrevY + dvY - rotY;
            float residX = odoVx - vPredX;
            float residY = odoVy - vPredY;
            float residNorm = (float) Math.sqrt(residX * residX + residY * residY);
            float alpha = residNorm > m_cfThresh ? 0.98f : m_cfAlpha;
            vCfX = vPredX + (1.0f - alpha) * residX;
            vCfY = vPredY + (1.0f - alpha) * residY;
            baseVx = vCfX;
            baseVy = vCfY;

            int cfIdx = H + inDim;
            m_headBufA[cfIdx] = vCfX * 0.5f;
            m_headBufA[cfIdx + 1] = vCfY * 0.5f;
            m_headBufA[cfIdx + 2] = residX * 0.5f;
            m_headBufA[cfIdx + 3] = residY * 0.5f;
        } else {
            baseVx = odoVx;
            baseVy = odoVy;
        }

        // Write updated hidden state (safe even when hOut == hIn)
        System.arraycopy(m_hLayerScratch, 0, hOut, 0, L * H);
        if (m_useCf) {
            hOut[L * H] = vCfX;
            hOut[L * H + 1] = vCfY;
        }

        // 5. MLP head forward pass
        float[] curIn = m_headBufA;
        float[] curOut = m_headBufB;
        int nHead = m_headWeights.length;
        for (int k = 0; k < nHead; k++) {
            int lIn = m_headInDims[k];
            int lOut = m_headOutDims[k];
            matVecAddBias(m_headWeights[k], curIn, m_headBiases[k], lOut, lIn, curOut);
            if (k < nHead - 1) {
                for (int j = 0; j < lOut; j++) {
                    float v = curOut[j];
                    curOut[j] = v >= 0.0f ? v : (float) Math.expm1(v);
                }
            }
            float[] tmp = curIn;
            curIn = curOut;
            curOut = tmp;
        }
        // curIn now holds z [11] (or [10] when !m_useCf)
        float vx = baseVx + curIn[0] * m_outScale[0];
        float vy = baseVy + curIn[1] * m_outScale[1];
        float wz = odoWz + curIn[2] * m_outScale[2];
        if (m_useCf) {
            float gate = sigmoid(curIn[OUT_DIM]);
            vx = gate * vx + (1.0f - gate) * odoVx;
            vy = gate * vy + (1.0f - gate) * odoVy;
        }

        yOut[0] = vx;
        yOut[1] = vy;
        yOut[2] = wz;
        yOut[3] = clamp(curIn[3] + m_totalLogvarOffset[0], -12.0f, 4.0f);
        yOut[4] = clamp(curIn[4] + m_totalLogvarOffset[1], -12.0f, 4.0f);
        yOut[5] = clamp(curIn[5] + m_totalLogvarOffset[2], -12.0f, 4.0f);
        yOut[6] = curIn[6];
        yOut[7] = curIn[7];
        yOut[8] = curIn[8];
        yOut[9] = curIn[9];
    }

    private void computeOdometry(float[] x, float[] out3) {
        if (m_modelKind != 2) {
            out3[0] = x[24] * SwerveFeatureCanonicalizer.UNIV_VEL_SCALE;
            out3[1] = x[25] * SwerveFeatureCanonicalizer.UNIV_VEL_SCALE;
            out3[2] = x[37] / SwerveFeatureCanonicalizer.GYRO_SCALE;
            return;
        }
        // Legacy single-robot EstimatorGRU fallback
        float vx0 = 0.0f;
        float vy0 = 0.0f;
        for (int i = 0; i < 4; i++) {
            float az = (float) Math.atan2(x[i], x[4 + i]);
            float steerVel = x[8 + i] / SwerveFeatureCanonicalizer.STEER_VEL_SCALE;
            float wheelVel = x[16 + i] * m_legacyMaxWheelVel - m_legacyCoupleOverRatio * steerVel;
            float v = wheelVel * m_legacyWheelR;
            float vmx = v * (float) Math.cos(az);
            float vmy = v * (float) Math.sin(az);
            vx0 += m_legacyFkPinv[i] * vmx + m_legacyFkPinv[4 + i] * vmy;
            vy0 += m_legacyFkPinv[8 + i] * vmx + m_legacyFkPinv[12 + i] * vmy;
        }
        out3[0] = vx0;
        out3[1] = vy0;
        out3[2] = x[22] / SwerveFeatureCanonicalizer.GYRO_SCALE;
    }

    private static void matVecAddBias(
            float[] weight, float[] vec, float[] bias, int rows, int cols, float[] out) {
        final int limit4 = cols & ~3;
        int rowOff = 0;
        for (int r = 0; r < rows; r++) {
            float acc0 = bias[r];
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            int c = 0;
            for (; c < limit4; c += 4) {
                int idx = rowOff + c;
                acc0 = Math.fma(weight[idx], vec[c], acc0);
                acc1 = Math.fma(weight[idx + 1], vec[c + 1], acc1);
                acc2 = Math.fma(weight[idx + 2], vec[c + 2], acc2);
                acc3 = Math.fma(weight[idx + 3], vec[c + 3], acc3);
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; c < cols; c++) {
                acc = Math.fma(weight[rowOff + c], vec[c], acc);
            }
            out[r] = acc;
            rowOff += cols;
        }
    }

    private static void matVecAddBiasSlice(
            float[] weight,
            float[] vec,
            int vecOffset,
            float[] bias,
            int rows,
            int cols,
            float[] out) {
        final int limit4 = cols & ~3;
        int rowOff = 0;
        for (int r = 0; r < rows; r++) {
            float acc0 = bias[r];
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            int c = 0;
            for (; c < limit4; c += 4) {
                int wIdx = rowOff + c;
                int vIdx = vecOffset + c;
                acc0 = Math.fma(weight[wIdx], vec[vIdx], acc0);
                acc1 = Math.fma(weight[wIdx + 1], vec[vIdx + 1], acc1);
                acc2 = Math.fma(weight[wIdx + 2], vec[vIdx + 2], acc2);
                acc3 = Math.fma(weight[wIdx + 3], vec[vIdx + 3], acc3);
            }
            float acc = (acc0 + acc1) + (acc2 + acc3);
            for (; c < cols; c++) {
                acc = Math.fma(weight[rowOff + c], vec[vecOffset + c], acc);
            }
            out[r] = acc;
            rowOff += cols;
        }
    }

    private static float sigmoid(float v) {
        return 1.0f / (1.0f + (float) Math.exp(-v));
    }

    private static float clamp(float v, float lo, float hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }
}
