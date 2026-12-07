package com.ctre.phoenix6;

/** CTRE Phoenix 6 status codes. */
public enum StatusCode {
    OK(0),
    Timeout(-1001),
    Error(-1);

    public final int value;

    StatusCode(int value) {
        this.value = value;
    }

    public boolean isOK() {
        return this == OK;
    }
}
