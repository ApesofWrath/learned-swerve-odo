package frc.swerve.estimator;

import com.ctre.phoenix6.swerve.SwerveDrivetrainConstants;
import com.ctre.phoenix6.swerve.SwerveModuleConstants;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Properties;
import org.wpilib.math.geometry.Translation2d;
import org.wpilib.math.geometry.Translation3d;
import org.wpilib.math.kinematics.SwerveDriveKinematics;

/**
 * Immutable physical, electrical, and model configuration for learned swerve odometry.
 *
 * <p>Mirrors {@code frc_swerve.robot.spec.RobotSpec} and the exported {@code robot_estimator.json}
 * bundle. Can be loaded directly from a deploy directory ({@link #fromDeployDirectory(Path)}), a
 * {@code .properties} file ({@link #fromPropertiesFile(Path)}), CTRE Phoenix 6 Tuner X constants
 * ({@link #builderFromPhoenixConstants(SwerveDrivetrainConstants, SwerveModuleConstants[])}), or a
 * manual {@link Builder}.
 */
public final class RobotEstimatorConfig {
    public static final double GRAVITY = 9.81;
    public static final int ROBOT_PARAM_DIM = 16;
    public static final int DEFAULT_IN_DIM = 68;
    public static final int DEFAULT_STATE_DIM = 1026;

    /** Standard nominal motor torque constants Kt [N*m/A] matching frc_swerve/config/motors.yaml. */
    public static final double KT_KRAKEN_X60_FOC = 9.362 / 476.1;
    public static final double KT_KRAKEN_X60 = 7.157 / 374.4;
    public static final double KT_KRAKEN_X44_FOC = 5.011 / 329.2;
    public static final double KT_KRAKEN_X44 = 4.113 / 279.1;
    public static final double KT_FALCON_500_FOC = 5.84 / 304.0;
    public static final double KT_FALCON_500 = 4.69 / 257.0;
    public static final double KT_NEO_VORTEX = 3.6 / 211.0;
    public static final double KT_NEO = 2.6 / 105.0;
    public static final double KT_NEO_550 = 0.97 / 100.0;

    private final String m_robotName;
    private final double m_controlDtSeconds;
    private final Translation2d[] m_moduleTranslations;
    private final SwerveDriveKinematics m_kinematics;
    private final double[] m_moduleX;
    private final double[] m_moduleY;
    private final double m_wheelRadiusMeters;
    private final double m_driveRatio;
    private final double m_steerRatio;
    private final double m_coupleRatio;
    private final double m_coupleOverRatio;
    private final double m_driveKtNmPerAmp;
    private final double m_steerKtNmPerAmp;
    private final double m_driveForcePerAmpNewtons;
    private final double m_steerTorquePerAmpNm;
    private final double m_wheelNormalLoadNewtons;
    private final double m_massKg;
    private final double m_cgHeightMeters;
    private final Translation3d m_imuOffsetMeters;
    private final double m_bumperLengthMeters;
    private final double m_bumperWidthMeters;
    private final double m_bumperHeightMeters;
    private final double m_bumperClearanceMeters;
    private final int m_inDim;
    private final int m_stateDim;
    private final String m_onnxFileName;
    private final String m_onnxInt8FileName;
    private final String m_nativeBinFileName;
    private final float[] m_robotParamsP;

    private RobotEstimatorConfig(Builder b) {
        if (b.m_moduleTranslations == null || b.m_moduleTranslations.length != 4) {
            throw new IllegalArgumentException("Exactly 4 swerve module translations [FL, FR, BL, BR] are required");
        }
        m_robotName = Objects.requireNonNull(b.m_robotName, "robotName");
        m_controlDtSeconds = b.m_controlDtSeconds;
        m_moduleTranslations = Arrays.copyOf(b.m_moduleTranslations, 4);
        m_kinematics = new SwerveDriveKinematics(m_moduleTranslations);
        m_moduleX = new double[4];
        m_moduleY = new double[4];
        for (int i = 0; i < 4; i++) {
            m_moduleX[i] = m_moduleTranslations[i].getX();
            m_moduleY[i] = m_moduleTranslations[i].getY();
        }
        m_wheelRadiusMeters = b.m_wheelRadiusMeters;
        m_driveRatio = b.m_driveRatio;
        m_steerRatio = b.m_steerRatio;
        m_coupleRatio = b.m_coupleRatio;
        m_coupleOverRatio = m_coupleRatio / m_driveRatio;
        m_driveKtNmPerAmp = b.m_driveKtNmPerAmp;
        m_steerKtNmPerAmp = b.m_steerKtNmPerAmp;
        m_driveForcePerAmpNewtons = m_driveKtNmPerAmp * m_driveRatio / Math.max(m_wheelRadiusMeters, 0.02);
        m_steerTorquePerAmpNm = m_steerKtNmPerAmp * m_steerRatio;
        m_massKg = b.m_massKg;
        m_wheelNormalLoadNewtons = Math.max(m_massKg * GRAVITY / 4.0, 20.0);
        m_cgHeightMeters = b.m_cgHeightMeters;
        m_imuOffsetMeters = Objects.requireNonNull(b.m_imuOffsetMeters, "imuOffsetMeters");
        m_bumperLengthMeters = b.m_bumperLengthMeters;
        m_bumperWidthMeters = b.m_bumperWidthMeters;
        m_bumperHeightMeters = b.m_bumperHeightMeters;
        m_bumperClearanceMeters = b.m_bumperClearanceMeters;
        m_inDim = b.m_inDim;
        m_stateDim = b.m_stateDim;
        m_onnxFileName = b.m_onnxFileName;
        m_onnxInt8FileName = b.m_onnxInt8FileName;
        m_nativeBinFileName = b.m_nativeBinFileName;

        m_robotParamsP = new float[ROBOT_PARAM_DIM];
        for (int i = 0; i < 4; i++) {
            m_robotParamsP[2 * i] = (float) m_moduleX[i];
            m_robotParamsP[2 * i + 1] = (float) m_moduleY[i];
        }
        m_robotParamsP[8] = (float) m_wheelRadiusMeters;
        m_robotParamsP[9] = (float) m_bumperLengthMeters;
        m_robotParamsP[10] = (float) m_bumperWidthMeters;
        m_robotParamsP[11] = (float) m_bumperHeightMeters;
        m_robotParamsP[12] = (float) m_bumperClearanceMeters;
        m_robotParamsP[13] = (float) (m_massKg / 60.0);
        m_robotParamsP[14] = (float) m_cgHeightMeters;
        m_robotParamsP[15] = (float) m_coupleOverRatio;
    }

    public static Builder builder() {
        return new Builder();
    }

    /**
     * Seed a {@link Builder} from CTRE Phoenix 6 {@link SwerveDrivetrainConstants} and 4 {@link
     * SwerveModuleConstants} (in order FL, FR, BL, BR). Call {@code .massKg(...)}, {@code
     * .imuOffsetMeters(...)}, etc. to customize non-Tuner parameters before {@code .build()}.
     */
    public static Builder builderFromPhoenixConstants(
            SwerveDrivetrainConstants drivetrainConstants,
            SwerveModuleConstants<?, ?, ?>... modules) {
        Objects.requireNonNull(drivetrainConstants, "drivetrainConstants");
        if (modules == null || modules.length != 4) {
            throw new IllegalArgumentException("Expected 4 SwerveModuleConstants [FL, FR, BL, BR]");
        }
        Translation2d[] locs = new Translation2d[4];
        double minX = Double.POSITIVE_INFINITY;
        double maxX = Double.NEGATIVE_INFINITY;
        double minY = Double.POSITIVE_INFINITY;
        double maxY = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < 4; i++) {
            locs[i] = new Translation2d(modules[i].LocationX, modules[i].LocationY);
            minX = Math.min(minX, modules[i].LocationX);
            maxX = Math.max(maxX, modules[i].LocationX);
            minY = Math.min(minY, modules[i].LocationY);
            maxY = Math.max(maxY, modules[i].LocationY);
        }
        // Standard 2.625 in module inset + 3.25 in bumpers per side when not overridden
        double defaultMargin = 2.0 * (2.625 + 3.25) * 0.0254;
        SwerveModuleConstants<?, ?, ?> m0 = modules[0];
        return builder()
                .robotName("ctre_tuner_swerve")
                .moduleTranslations(locs)
                .wheelRadiusMeters(m0.WheelRadius)
                .driveRatio(m0.DriveMotorGearRatio)
                .steerRatio(m0.SteerMotorGearRatio)
                .coupleRatio(m0.CouplingGearRatio)
                .driveKtNmPerAmp(KT_KRAKEN_X60_FOC)
                .steerKtNmPerAmp(KT_KRAKEN_X60_FOC)
                .bumperLengthMeters((maxX - minX) + defaultMargin)
                .bumperWidthMeters((maxY - minY) + defaultMargin);
    }

    /**
     * Load {@code robot_estimator.json} from an exported deploy folder (or direct file path).
     */
    public static RobotEstimatorConfig fromDeployDirectory(Path deployDirOrJsonFile) throws IOException {
        Path file = Files.isDirectory(deployDirOrJsonFile)
                ? deployDirOrJsonFile.resolve("robot_estimator.json")
                : deployDirOrJsonFile;
        String content = Files.readString(file, StandardCharsets.UTF_8);
        return fromJsonString(content);
    }

    /** Parse an exported {@code robot_estimator.json} payload without external JSON dependencies. */
    @SuppressWarnings("unchecked")
    public static RobotEstimatorConfig fromJsonString(String json) {
        Map<String, Object> root = (Map<String, Object>) new MiniJsonParser(json).parseValue();
        Map<String, Object> geom = (Map<String, Object>) root.get("geometry");
        Map<String, Object> inert = (Map<String, Object>) root.get("inertial");
        Map<String, Object> dt = (Map<String, Object>) root.get("drivetrain");
        Map<String, Object> model = (Map<String, Object>) root.get("model");

        List<Object> mposList = (List<Object>) geom.get("module_positions_m");
        Translation2d[] locs = new Translation2d[4];
        for (int i = 0; i < 4; i++) {
            List<Object> xy = (List<Object>) mposList.get(i);
            locs[i] = new Translation2d(num(xy.get(0)), num(xy.get(1)));
        }
        List<Object> imuList = (List<Object>) inert.get("imu_offset_xyz_m");
        Translation3d imu = new Translation3d(num(imuList.get(0)), num(imuList.get(1)), num(imuList.get(2)));

        Builder b = builder()
                .robotName(String.valueOf(root.getOrDefault("robot_name", "swerve_robot")))
                .controlDtSeconds(num(root.getOrDefault("control_dt", 0.02)))
                .moduleTranslations(locs)
                .wheelRadiusMeters(num(geom.get("wheel_radius_m")))
                .bumperLengthMeters(num(geom.get("bumper_length_x_m")))
                .bumperWidthMeters(num(geom.get("bumper_width_y_m")))
                .bumperHeightMeters(num(geom.get("bumper_height_m")))
                .bumperClearanceMeters(num(geom.get("bumper_z_bottom_m")))
                .massKg(num(inert.get("mass_kg")))
                .cgHeightMeters(num(inert.get("cg_height_m")))
                .imuOffsetMeters(imu)
                .driveRatio(num(dt.get("drive_ratio")))
                .steerRatio(num(dt.get("steer_ratio")))
                .coupleRatio(num(dt.get("couple_ratio")))
                .driveKtNmPerAmp(num(dt.get("drive_kt_nm_per_amp")))
                .steerKtNmPerAmp(num(dt.get("steer_kt_nm_per_amp")));

        if (model != null) {
            if (model.containsKey("in_dim")) {
                b.inDim((int) Math.round(num(model.get("in_dim"))));
            }
            if (model.containsKey("state_dim")) {
                b.stateDim((int) Math.round(num(model.get("state_dim"))));
            }
            if (model.containsKey("onnx_file")) {
                b.onnxFileName(String.valueOf(model.get("onnx_file")));
            }
            if (model.containsKey("onnx_int8_file")) {
                b.onnxInt8FileName(String.valueOf(model.get("onnx_int8_file")));
            }
            if (model.containsKey("native_bin_file")) {
                b.nativeBinFileName(String.valueOf(model.get("native_bin_file")));
            }
        }
        return b.build();
    }

    /** Load configuration from a Java {@code .properties} file. */
    public static RobotEstimatorConfig fromPropertiesFile(Path propertiesPath) throws IOException {
        Properties props = new Properties();
        try (Reader r = Files.newBufferedReader(propertiesPath, StandardCharsets.UTF_8)) {
            props.load(r);
        }
        Translation2d[] locs = new Translation2d[] {
            new Translation2d(prop(props, "fl.x"), prop(props, "fl.y")),
            new Translation2d(prop(props, "fr.x"), prop(props, "fr.y")),
            new Translation2d(prop(props, "bl.x"), prop(props, "bl.y")),
            new Translation2d(prop(props, "br.x"), prop(props, "br.y"))
        };
        return builder()
                .robotName(props.getProperty("robot.name", "swerve_robot"))
                .controlDtSeconds(Double.parseDouble(props.getProperty("control.dt", "0.02")))
                .moduleTranslations(locs)
                .wheelRadiusMeters(prop(props, "wheel.radius"))
                .driveRatio(prop(props, "drive.ratio"))
                .steerRatio(prop(props, "steer.ratio"))
                .coupleRatio(Double.parseDouble(props.getProperty("couple.ratio", "0.0")))
                .driveKtNmPerAmp(Double.parseDouble(props.getProperty("drive.kt", String.valueOf(KT_KRAKEN_X60_FOC))))
                .steerKtNmPerAmp(Double.parseDouble(props.getProperty("steer.kt", String.valueOf(KT_KRAKEN_X60_FOC))))
                .massKg(prop(props, "mass.kg"))
                .cgHeightMeters(Double.parseDouble(props.getProperty("cg.height", "0.14")))
                .imuOffsetMeters(new Translation3d(
                        Double.parseDouble(props.getProperty("imu.x", "0.0")),
                        Double.parseDouble(props.getProperty("imu.y", "0.0")),
                        Double.parseDouble(props.getProperty("imu.z", "0.09"))))
                .bumperLengthMeters(prop(props, "bumper.length"))
                .bumperWidthMeters(prop(props, "bumper.width"))
                .bumperHeightMeters(Double.parseDouble(props.getProperty("bumper.height", "0.127")))
                .bumperClearanceMeters(Double.parseDouble(props.getProperty("bumper.clearance", "0.057")))
                .build();
    }

    private static double prop(Properties p, String key) {
        String v = p.getProperty(key);
        if (v == null) {
            throw new IllegalArgumentException("Missing required property: " + key);
        }
        return Double.parseDouble(v.trim());
    }

    private static double num(Object o) {
        if (o instanceof Number n) {
            return n.doubleValue();
        }
        return Double.parseDouble(String.valueOf(o));
    }

    public String getRobotName() {
        return m_robotName;
    }

    public double getControlDtSeconds() {
        return m_controlDtSeconds;
    }

    public Translation2d[] getModuleTranslations() {
        return Arrays.copyOf(m_moduleTranslations, m_moduleTranslations.length);
    }

    public SwerveDriveKinematics getKinematics() {
        return m_kinematics;
    }

    double moduleX(int index) {
        return m_moduleX[index];
    }

    double moduleY(int index) {
        return m_moduleY[index];
    }

    public double getWheelRadiusMeters() {
        return m_wheelRadiusMeters;
    }

    public double getDriveRatio() {
        return m_driveRatio;
    }

    public double getSteerRatio() {
        return m_steerRatio;
    }

    public double getCoupleRatio() {
        return m_coupleRatio;
    }

    public double getCoupleOverRatio() {
        return m_coupleOverRatio;
    }

    public double getDriveKtNmPerAmp() {
        return m_driveKtNmPerAmp;
    }

    public double getSteerKtNmPerAmp() {
        return m_steerKtNmPerAmp;
    }

    public double getDriveForcePerAmpNewtons() {
        return m_driveForcePerAmpNewtons;
    }

    public double getSteerTorquePerAmpNm() {
        return m_steerTorquePerAmpNm;
    }

    public double getWheelNormalLoadNewtons() {
        return m_wheelNormalLoadNewtons;
    }

    public double getMassKg() {
        return m_massKg;
    }

    public double getCgHeightMeters() {
        return m_cgHeightMeters;
    }

    public Translation3d getImuOffsetMeters() {
        return m_imuOffsetMeters;
    }

    public double getBumperLengthMeters() {
        return m_bumperLengthMeters;
    }

    public double getBumperWidthMeters() {
        return m_bumperWidthMeters;
    }

    public double getBumperHeightMeters() {
        return m_bumperHeightMeters;
    }

    public double getBumperClearanceMeters() {
        return m_bumperClearanceMeters;
    }

    public int getInDim() {
        return m_inDim;
    }

    public int getStateDim() {
        return m_stateDim;
    }

    public String getOnnxFileName() {
        return m_onnxFileName;
    }

    public String getOnnxInt8FileName() {
        return m_onnxInt8FileName;
    }

    public String getNativeBinFileName() {
        return m_nativeBinFileName;
    }

    /** Copy the 16-element conditioning vector {@code p} into {@code out16} with zero allocations. */
    public void copyRobotParamsInto(float[] out16) {
        System.arraycopy(m_robotParamsP, 0, out16, 0, ROBOT_PARAM_DIM);
    }

    /** Return a copy of the 16-element static conditioning vector {@code p}. */
    public float[] toParamArray() {
        return Arrays.copyOf(m_robotParamsP, ROBOT_PARAM_DIM);
    }

    /** Fluent builder for {@link RobotEstimatorConfig}. */
    public static final class Builder {
        private String m_robotName = "x2st_26x26";
        private double m_controlDtSeconds = 0.02;
        private Translation2d[] m_moduleTranslations = new Translation2d[] {
            new Translation2d(0.2794, 0.2794),
            new Translation2d(0.2794, -0.2794),
            new Translation2d(-0.2794, 0.2794),
            new Translation2d(-0.2794, -0.2794)
        };
        private double m_wheelRadiusMeters = 1.75 * 0.0254;
        private double m_driveRatio = 4.6667;
        private double m_steerRatio = 25.9;
        private double m_coupleRatio = 1.5556;
        private double m_driveKtNmPerAmp = KT_KRAKEN_X60_FOC;
        private double m_steerKtNmPerAmp = KT_KRAKEN_X44_FOC;
        private double m_massKg = 130.0 * 0.45359237;
        private double m_cgHeightMeters = 4.4 * 0.0254;
        private Translation3d m_imuOffsetMeters = new Translation3d(0.0, 0.0, 3.6 * 0.0254);
        private double m_bumperLengthMeters = 32.5 * 0.0254;
        private double m_bumperWidthMeters = 32.5 * 0.0254;
        private double m_bumperHeightMeters = 5.0 * 0.0254;
        private double m_bumperClearanceMeters = 2.5 * 0.0254;
        private int m_inDim = DEFAULT_IN_DIM;
        private int m_stateDim = DEFAULT_STATE_DIM;
        private String m_onnxFileName = "estimator.onnx";
        private String m_onnxInt8FileName = "estimator_int8.onnx";
        private String m_nativeBinFileName = "estimator.bin";

        public Builder robotName(String name) {
            m_robotName = name;
            return this;
        }

        public Builder controlDtSeconds(double dt) {
            m_controlDtSeconds = dt;
            return this;
        }

        public Builder moduleTranslations(Translation2d... translations) {
            m_moduleTranslations = Arrays.copyOf(translations, translations.length);
            return this;
        }

        public Builder wheelRadiusMeters(double r) {
            m_wheelRadiusMeters = r;
            return this;
        }

        public Builder driveRatio(double r) {
            m_driveRatio = r;
            return this;
        }

        public Builder steerRatio(double r) {
            m_steerRatio = r;
            return this;
        }

        public Builder coupleRatio(double r) {
            m_coupleRatio = r;
            return this;
        }

        public Builder driveKtNmPerAmp(double kt) {
            m_driveKtNmPerAmp = kt;
            return this;
        }

        public Builder steerKtNmPerAmp(double kt) {
            m_steerKtNmPerAmp = kt;
            return this;
        }

        public Builder massKg(double kg) {
            m_massKg = kg;
            return this;
        }

        public Builder cgHeightMeters(double z) {
            m_cgHeightMeters = z;
            return this;
        }

        public Builder imuOffsetMeters(Translation3d offset) {
            m_imuOffsetMeters = offset;
            return this;
        }

        public Builder imuOffsetMeters(double x, double y, double z) {
            m_imuOffsetMeters = new Translation3d(x, y, z);
            return this;
        }

        public Builder bumperLengthMeters(double length) {
            m_bumperLengthMeters = length;
            return this;
        }

        public Builder bumperWidthMeters(double width) {
            m_bumperWidthMeters = width;
            return this;
        }

        public Builder bumperHeightMeters(double height) {
            m_bumperHeightMeters = height;
            return this;
        }

        public Builder bumperClearanceMeters(double clearance) {
            m_bumperClearanceMeters = clearance;
            return this;
        }

        public Builder inDim(int dim) {
            m_inDim = dim;
            return this;
        }

        public Builder stateDim(int dim) {
            m_stateDim = dim;
            return this;
        }

        public Builder onnxFileName(String name) {
            m_onnxFileName = name;
            return this;
        }

        public Builder onnxInt8FileName(String name) {
            m_onnxInt8FileName = name;
            return this;
        }

        public Builder nativeBinFileName(String name) {
            m_nativeBinFileName = name;
            return this;
        }

        public RobotEstimatorConfig build() {
            return new RobotEstimatorConfig(this);
        }
    }

    /** Zero-dependency RFC-8259 recursive-descent JSON parser for robot_estimator.json. */
    static final class MiniJsonParser {
        private final String m_s;
        private int m_pos = 0;

        MiniJsonParser(String s) {
            m_s = s;
        }

        Object parseValue() {
            skipWs();
            if (m_pos >= m_s.length()) {
                throw new IllegalArgumentException("Unexpected end of JSON");
            }
            char c = m_s.charAt(m_pos);
            return switch (c) {
                case '{' -> parseObject();
                case '[' -> parseArray();
                case '"' -> parseString();
                case 't', 'f' -> parseBoolean();
                case 'n' -> parseNull();
                default -> parseNumber();
            };
        }

        private Map<String, Object> parseObject() {
            Map<String, Object> map = new LinkedHashMap<>();
            m_pos++; // '{'
            skipWs();
            if (m_pos < m_s.length() && m_s.charAt(m_pos) == '}') {
                m_pos++;
                return map;
            }
            while (true) {
                skipWs();
                String key = parseString();
                skipWs();
                expect(':');
                Object val = parseValue();
                map.put(key, val);
                skipWs();
                char c = m_s.charAt(m_pos++);
                if (c == '}') {
                    return map;
                }
                if (c != ',') {
                    throw new IllegalArgumentException("Expected ',' or '}' at pos " + (m_pos - 1));
                }
            }
        }

        private List<Object> parseArray() {
            List<Object> list = new ArrayList<>();
            m_pos++; // '['
            skipWs();
            if (m_pos < m_s.length() && m_s.charAt(m_pos) == ']') {
                m_pos++;
                return list;
            }
            while (true) {
                list.add(parseValue());
                skipWs();
                char c = m_s.charAt(m_pos++);
                if (c == ']') {
                    return list;
                }
                if (c != ',') {
                    throw new IllegalArgumentException("Expected ',' or ']' at pos " + (m_pos - 1));
                }
            }
        }

        private String parseString() {
            expect('"');
            StringBuilder sb = new StringBuilder();
            while (m_pos < m_s.length()) {
                char c = m_s.charAt(m_pos++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c == '\\') {
                    char esc = m_s.charAt(m_pos++);
                    switch (esc) {
                        case '"', '\\', '/' -> sb.append(esc);
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'n' -> sb.append('\n');
                        case 'r' -> sb.append('\r');
                        case 't' -> sb.append('\t');
                        case 'u' -> {
                            String hex = m_s.substring(m_pos, m_pos + 4);
                            m_pos += 4;
                            sb.append((char) Integer.parseInt(hex, 16));
                        }
                        default -> throw new IllegalArgumentException("Invalid escape: \\" + esc);
                    }
                } else {
                    sb.append(c);
                }
            }
            throw new IllegalArgumentException("Unterminated string");
        }

        private Boolean parseBoolean() {
            if (m_s.startsWith("true", m_pos)) {
                m_pos += 4;
                return Boolean.TRUE;
            }
            if (m_s.startsWith("false", m_pos)) {
                m_pos += 5;
                return Boolean.FALSE;
            }
            throw new IllegalArgumentException("Invalid token at pos " + m_pos);
        }

        private Object parseNull() {
            if (m_s.startsWith("null", m_pos)) {
                m_pos += 4;
                return null;
            }
            throw new IllegalArgumentException("Invalid token at pos " + m_pos);
        }

        private Double parseNumber() {
            int start = m_pos;
            while (m_pos < m_s.length()) {
                char c = m_s.charAt(m_pos);
                if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
                    m_pos++;
                } else {
                    break;
                }
            }
            return Double.valueOf(m_s.substring(start, m_pos));
        }

        private void skipWs() {
            while (m_pos < m_s.length() && Character.isWhitespace(m_s.charAt(m_pos))) {
                m_pos++;
            }
        }

        private void expect(char expected) {
            if (m_pos >= m_s.length() || m_s.charAt(m_pos) != expected) {
                throw new IllegalArgumentException("Expected '" + expected + "' at pos " + m_pos);
            }
            m_pos++;
        }
    }
}
