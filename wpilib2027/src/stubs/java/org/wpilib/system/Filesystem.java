package org.wpilib.system;

import java.io.File;

/** 2027 WPILib SystemCore filesystem paths. */
public final class Filesystem {
    private Filesystem() {}

    public static File getDeployDirectory() {
        String override = System.getProperty("wpilib.deploy.dir");
        if (override != null && !override.isEmpty()) {
            return new File(override);
        }
        return new File("src/main/deploy");
    }
}
