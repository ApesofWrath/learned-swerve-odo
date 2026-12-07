package ai.onnxruntime;

/** Checked exception thrown by ONNX Runtime Java bindings. */
public class OrtException extends Exception {
    private static final long serialVersionUID = 1L;
    public OrtException(String message) {
        super(message);
    }

    public OrtException(String message, Throwable cause) {
        super(message, cause);
    }
}
