#include <jni.h>

#include "flip_solver.h"

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeCreate(
        JNIEnv* /*env*/, jclass /*clazz*/, jint nx, jint ny, jint count) {
    return reinterpret_cast<jlong>(new FlipSolver(nx, ny, count));
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeStep(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle,
        jfloat gx, jfloat gy, jfloat dt) {
    if (handle != 0) {
        reinterpret_cast<FlipSolver*>(handle)->step(gx, gy, dt);
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeGetParticles(
        JNIEnv* env, jclass /*clazz*/, jlong handle, jfloatArray array) {
    if (handle == 0 || array == nullptr) return;
    FlipSolver* solver = reinterpret_cast<FlipSolver*>(handle);
    const jsize length = env->GetArrayLength(array);
    if (length < solver->particleCount() * 3) return;

    jfloat* buffer = env->GetFloatArrayElements(array, nullptr);
    if (buffer != nullptr) {
        solver->writeParticles(buffer);
        env->ReleaseFloatArrayElements(array, buffer, 0);
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeReset(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
    if (handle != 0) {
        reinterpret_cast<FlipSolver*>(handle)->reset();
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeSetShape(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle, jint shape) {
    if (handle != 0) {
        reinterpret_cast<FlipSolver*>(handle)->setShape(shape);
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeSetAspect(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle, jfloat aspect) {
    if (handle != 0) {
        reinterpret_cast<FlipSolver*>(handle)->setAspect(aspect);
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeDestroy(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
    delete reinterpret_cast<FlipSolver*>(handle);
}

} // extern "C"
