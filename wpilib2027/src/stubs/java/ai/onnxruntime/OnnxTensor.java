package ai.onnxruntime;

import java.nio.FloatBuffer;

/** ONNX Runtime N-dimensional tensor handle. */
public class OnnxTensor implements OnnxValue {
    private final FloatBuffer m_buffer;
    private final long[] m_shape;

    private OnnxTensor(FloatBuffer buffer, long[] shape) {
        m_buffer = buffer;
        m_shape = shape;
    }

    public static OnnxTensor createTensor(OrtEnvironment env, FloatBuffer data, long[] shape) throws OrtException {
        return new OnnxTensor(data, shape);
    }

    public FloatBuffer getFloatBuffer() {
        return m_buffer;
    }

    public long[] getShape() {
        return m_shape;
    }

    @Override
    public Object getValue() {
        return m_buffer;
    }

    @Override
    public void close() {}
}
