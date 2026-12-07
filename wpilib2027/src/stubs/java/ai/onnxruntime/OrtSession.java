package ai.onnxruntime;

import java.util.Iterator;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** ONNX Runtime inference session API shim matching com.microsoft.onnxruntime:onnxruntime. */
public class OrtSession implements AutoCloseable {

    /** Session execution options. */
    public static class SessionOptions implements AutoCloseable {
        public enum OptLevel {
            NO_OPT,
            BASIC_OPT,
            EXTENDED_OPT,
            ALL_OPT
        }

        public void setIntraOpNumThreads(int numThreads) throws OrtException {}

        public void setInterOpNumThreads(int numThreads) throws OrtException {}

        public void setOptimizationLevel(OptLevel level) throws OrtException {}

        public void setMemoryPatternOptimization(boolean enable) throws OrtException {}

        @Override
        public void close() {}
    }

    /** Inference result container. */
    public interface Result extends Iterable<Map.Entry<String, OnnxValue>>, AutoCloseable {
        OnnxValue get(int index);

        Optional<OnnxValue> get(String key);

        int size();

        @Override
        Iterator<Map.Entry<String, OnnxValue>> iterator();

        @Override
        void close();
    }

    public Set<String> getInputNames() {
        return Set.of();
    }

    public Map<String, NodeInfo> getInputInfo() throws OrtException {
        return Map.of();
    }

    public Map<String, NodeInfo> getOutputInfo() throws OrtException {
        return Map.of();
    }

    public Result run(Map<String, ? extends OnnxTensor> inputs) throws OrtException {
        throw new OrtException("Stub OrtSession");
    }

    @Override
    public void close() throws OrtException {}
}
