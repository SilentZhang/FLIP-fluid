@echo off
REM All Android development data stays on D:. Run this in any new shell before using the tools.
set "JAVA_HOME=D:\AppDEV\jdk"
set "ANDROID_HOME=D:\AppDEV\sdk"
set "ANDROID_SDK_ROOT=D:\AppDEV\sdk"
set "ANDROID_USER_HOME=D:\AppDEV\.android"
set "ANDROID_AVD_HOME=D:\AppDEV\avd"
set "GRADLE_USER_HOME=D:\AppDEV\gradle"
set "TEMP=D:\AppDEV\temp"
set "TMP=D:\AppDEV\temp"
set "PATH=%JAVA_HOME%\bin;%ANDROID_HOME%\platform-tools;%ANDROID_HOME%\emulator;%PATH%"
echo Android environment is set to D:\AppDEV
