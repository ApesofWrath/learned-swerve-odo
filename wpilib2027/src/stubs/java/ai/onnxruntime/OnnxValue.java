package ai.onnxruntime;

/** Base value interface for ONNX Runtime outputs. */
public interface OnnxValue extends AutoCloseable {
    Object getValue() throws OrtException;

    @Override
    void close();
}
