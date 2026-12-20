package com.appdev.flipfluid;

/** JNI bridge to the native FLIP solver. */
public final class FluidNative {
    static {
        System.loadLibrary("flipfluid");
    }

    public static native long nativeCreate(int nx, int ny, int particleCount);

    public static native void nativeStep(long handle, float gx, float gy, float dt);

    public static native void nativeGetParticles(long handle, float[] out);

    public static native void nativeReset(long handle);

    public static native void nativeSetShape(long handle, int shape);

    public static native void nativeSetAspect(long handle, float aspect);

    public static native void nativeDestroy(long handle);

    // ---- True 3D FLIP solver (independent of the 2D solver above) ----
    public static native long nativeCreate3D(int n, int particleCount);

    public static native void nativeStep3D(long handle, float gx, float gy, float gz, float dt);

    // Writes 4 floats per particle: x, y, z, speed.
    public static native void nativeGetParticles3D(long handle, float[] out);

    public static native void nativeReset3D(long handle);

    public static native void nativeDestroy3D(long handle);

    private FluidNative() {
    }
}
