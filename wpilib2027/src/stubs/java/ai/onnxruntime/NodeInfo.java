package ai.onnxruntime;

/** Input/output node descriptor for ONNX Runtime sessions. */
public class NodeInfo {
    private final String m_name;
    private final TensorInfo m_info;

    public NodeInfo(String name, TensorInfo info) {
        m_name = name;
        m_info = info;
    }

    public String getName() {
        return m_name;
    }

    public Object getInfo() {
        return m_info;
    }
}
