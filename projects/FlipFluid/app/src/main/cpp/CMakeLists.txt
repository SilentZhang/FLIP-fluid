cmake_minimum_required(VERSION 3.22.1)

project("flipfluid")

add_library(
        flipfluid
        SHARED
        flip_solver.cpp
        jni_bridge.cpp
)

find_library(log-lib log)

target_link_libraries(
        flipfluid
        ${log-lib}
)

# HyperOS 4 / Android 15+ devices may use 16 KB memory pages.
# A 4 KB-aligned .so fails to load there and the app crashes on startup.
# 16 KB-aligned libraries still work on 4 KB devices.
target_link_options(flipfluid PRIVATE "-Wl,-z,max-page-size=16384")
