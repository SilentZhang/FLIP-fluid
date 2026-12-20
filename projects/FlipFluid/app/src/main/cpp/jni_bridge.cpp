#include <jni.h>

#include "flip_solver.h"
#include "flip_solver_3d.h"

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

JNIEXPORT jlong JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeCreate3D(
        JNIEnv* /*env*/, jclass /*clazz*/, jint n, jint count) {
    return reinterpret_cast<jlong>(new FlipSolver3D(n, count));
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeStep3D(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle,
        jfloat gx, jfloat gy, jfloat gz, jfloat dt) {
    if (handle != 0) {
        reinterpret_cast<FlipSolver3D*>(handle)->step(gx, gy, gz, dt);
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeGetParticles3D(
        JNIEnv* env, jclass /*clazz*/, jlong handle, jfloatArray array) {
    if (handle == 0 || array == nullptr) return;
    FlipSolver3D* solver = reinterpret_cast<FlipSolver3D*>(handle);
    const jsize length = env->GetArrayLength(array);
    if (length < solver->particleCount() * 4) return;
    jfloat* buffer = env->GetFloatArrayElements(array, nullptr);
    if (buffer != nullptr) {
        solver->writeParticles(buffer);
        env->ReleaseFloatArrayElements(array, buffer, 0);
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeReset3D(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
    if (handle != 0) {
        reinterpret_cast<FlipSolver3D*>(handle)->reset();
    }
}

JNIEXPORT void JNICALL
Java_com_appdev_flipfluid_FluidNative_nativeDestroy3D(
        JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
    delete reinterpret_cast<FlipSolver3D*>(handle);
}

} // extern "C"
