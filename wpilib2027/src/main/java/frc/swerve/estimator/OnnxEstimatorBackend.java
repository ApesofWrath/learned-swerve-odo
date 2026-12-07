package frc.swerve.estimator;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * High-performance ONNX Runtime inference backend for SystemCore ARM64 / x86_64.
 *
 * <p>Supports bound 2-input {@code (x, h_in)} and universal 3-input {@code (x, h_in, p)} ONNX
 * exports across {@code fp32}, {@code fp16}, and {@code int8} quantizations. Uses pre-allocated
 * direct native-order {@link FloatBuffer}s and reusable {@link OnnxTensor} wrappers so steady-state
 * 50 Hz inference avoids heap buffer copies.
 */
public final class OnnxEstimatorBackend implements EstimatorBackend {
    private final OrtEnvironment m_env;
    private final OrtSession m_session;
    private final boolean m_requiresParams;
    private final int m_inDim;
    private final int m_stateDim;
    private final int m_paramDim;

    private final FloatBuffer m_xDirect;
    private final FloatBuffer m_hDirect;
    private final FloatBuffer m_pDirect;

    private final OnnxTensor m_xTensor;
    private final OnnxTensor m_hTensor;
    private final OnnxTensor m_pTensor;
    private final Map<String, OnnxTensor> m_inputsMap;

    public OnnxEstimatorBackend(Path onnxModelPath, int intraOpThreads) throws OrtException {
        m_env = OrtEnvironment.getEnvironment();
        try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
            opts.setIntraOpNumThreads(Math.max(1, intraOpThreads));
            opts.setInterOpNumThreads(1);
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
            opts.setMemoryPatternOptimization(true);
            m_session = m_env.createSession(onnxModelPath.toAbsolutePath().toString(), opts);
        }

        Map<String, NodeInfo> inInfo = m_session.getInputInfo();
        m_requiresParams = inInfo.containsKey("p");
        m_inDim = extractFeatureDim(inInfo.get("x"), RobotEstimatorConfig.DEFAULT_IN_DIM);
        m_stateDim = extractFeatureDim(inInfo.get("h_in"), RobotEstimatorConfig.DEFAULT_STATE_DIM);
        m_paramDim = m_requiresParams ? extractFeatureDim(inInfo.get("p"), RobotEstimatorConfig.ROBOT_PARAM_DIM) : 0;

        m_xDirect = allocateDirectFloats(m_inDim);
        m_hDirect = allocateDirectFloats(m_stateDim);
        m_xTensor = OnnxTensor.createTensor(m_env, m_xDirect, new long[] {1L, m_inDim});
        m_hTensor = OnnxTensor.createTensor(m_env, m_hDirect, new long[] {1L, m_stateDim});

        m_inputsMap = new LinkedHashMap<>(4);
        m_inputsMap.put("x", m_xTensor);
        m_inputsMap.put("h_in", m_hTensor);
        if (m_requiresParams) {
            m_pDirect = allocateDirectFloats(m_paramDim);
            m_pTensor = OnnxTensor.createTensor(m_env, m_pDirect, new long[] {1L, m_paramDim});
            m_inputsMap.put("p", m_pTensor);
        } else {
            m_pDirect = null;
            m_pTensor = null;
        }
    }

    public OnnxEstimatorBackend(Path onnxModelPath) throws OrtException {
        this(onnxModelPath, 1);
    }

    public static OnnxEstimatorBackend fromDeployDirectory(Path deployDir, boolean preferInt8)
            throws OrtException {
        Path int8Path = deployDir.resolve("estimator_int8.onnx");
        Path fp32Path = deployDir.resolve("estimator.onnx");
        Path chosen = (preferInt8 && int8Path.toFile().exists()) ? int8Path : fp32Path;
        return new OnnxEstimatorBackend(chosen, 1);
    }

    private static int extractFeatureDim(NodeInfo info, int fallback) {
        if (info != null && info.getInfo() instanceof TensorInfo ti) {
            long[] shape = ti.getShape();
            if (shape != null && shape.length >= 2 && shape[1] > 0) {
                return (int) shape[1];
            }
        }
        return fallback;
    }

    private static FloatBuffer allocateDirectFloats(int count) {
        return ByteBuffer.allocateDirect(count * Float.BYTES)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer();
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
    public boolean requiresRobotParams() {
        return m_requiresParams;
    }

    @Override
    public void step(float[] x, float[] hIn, float[] pOrNull, float[] yOut, float[] hOut) {
        m_xDirect.rewind();
        m_xDirect.put(x, 0, m_inDim);
        m_xDirect.rewind();

        m_hDirect.rewind();
        m_hDirect.put(hIn, 0, m_stateDim);
        m_hDirect.rewind();

        if (m_requiresParams) {
            if (pOrNull == null || pOrNull.length < m_paramDim) {
                throw new IllegalArgumentException("3-input ONNX estimator requires robot params p[16]");
            }
            m_pDirect.rewind();
            m_pDirect.put(pOrNull, 0, m_paramDim);
            m_pDirect.rewind();
        }

        try (OrtSession.Result result = m_session.run(m_inputsMap)) {
            readOutputTensor(result.get(0), yOut, OUT_DIM);
            readOutputTensor(result.get(1), hOut, m_stateDim);
        } catch (OrtException e) {
            throw new RuntimeException("ONNX Runtime inference failed during 50 Hz odometry step", e);
        }
    }

    private static void readOutputTensor(OnnxValue value, float[] dest, int len) throws OrtException {
        if (value instanceof OnnxTensor tensor) {
            FloatBuffer fb = tensor.getFloatBuffer();
            fb.rewind();
            fb.get(dest, 0, len);
            return;
        }
        Object raw = value.getValue();
        if (raw instanceof float[][] arr2d) {
            System.arraycopy(arr2d[0], 0, dest, 0, len);
        } else if (raw instanceof float[] arr1d) {
            System.arraycopy(arr1d, 0, dest, 0, len);
        } else {
            throw new IllegalStateException("Unexpected ONNX output value type: " + raw);
        }
    }

    @Override
    public void close() {
        m_xTensor.close();
        m_hTensor.close();
        if (m_pTensor != null) {
            m_pTensor.close();
        }
        try {
            m_session.close();
        } catch (OrtException ignored) {
            // Ignore shutdown errors
        }
    }
}
