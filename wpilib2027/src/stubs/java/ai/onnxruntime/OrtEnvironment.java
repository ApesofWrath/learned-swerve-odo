package ai.onnxruntime;

/** ONNX Runtime execution environment singleton. */
public class OrtEnvironment implements AutoCloseable {
    private static final OrtEnvironment INSTANCE = new OrtEnvironment();

    public static OrtEnvironment getEnvironment() {
        return INSTANCE;
    }

    public OrtSession createSession(String modelPath, OrtSession.SessionOptions options) throws OrtException {
        throw new OrtException(
                "ONNX Runtime native JNI library (com.microsoft.onnxruntime) is not on the runtime classpath; "
                        + "use NativeFloatEstimatorBackend for pure-Java execution or run via Gradle with onnxruntime.");
    }

    @Override
    public void close() {}
}
