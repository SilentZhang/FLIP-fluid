cmake_minimum_required(VERSION 3.22.1)

project("flipfluid")

add_library(
        flipfluid
        SHARED
        flip_solver.cpp
        flip_solver_3d.cpp
        jni_bridge.cpp
)

find_library(log-lib log)

target_link_libraries(
        flipfluid
        ${log-lib}
)

# HyperOS 4 / Android 15+ devices may use 16 KB memory pages.
# A 4 KB-aligned .so fails to load there and the app crashes on startup.
# 16 KB-aligned libraries still work on 4 KB devices. Google Play also
# requires 16 KB support for apps targeting Android 15+ (NDK r26 < r28,
# so both linker flags are needed explicitly).
target_link_options(flipfluid PRIVATE
        "-Wl,-z,max-page-size=16384"
        "-Wl,-z,common-page-size=16384")
