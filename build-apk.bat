@echo off
call "D:\AppDEV\setup-env.bat"
cd /d "D:\AppDEV\projects\FlipFluid"
call gradlew.bat assembleDebug
echo.
echo APK: D:\AppDEV\projects\FlipFluid\app\build\outputs\apk\debug\app-debug.apk
