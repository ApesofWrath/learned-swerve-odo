package ai.onnxruntime;

/** Tensor shape & type metadata for ONNX Runtime session inspection. */
public class TensorInfo {
    private final long[] m_shape;

    public TensorInfo(long[] shape) {
        m_shape = shape;
    }

    public long[] getShape() {
        return m_shape;
    }
}
