# Android FLIP 流体仿真开发环境

所有 Android 开发工具、SDK、NDK、模拟器、Gradle 缓存、IDE 配置**全部位于 `D:\AppDEV`**，
不使用 C 盘存放开发数据。

## 目录结构

```
D:\AppDEV\
├─ setup-env.bat          # 在任何新命令行窗口先运行它，设置全部环境变量
├─ build-apk.bat          # 一键构建 debug APK
├─ launch-studio.bat      # 用 D 盘配置启动 Android Studio
├─ jdk\                   # Temurin JDK 17.0.21.1
├─ sdk\                   # Android SDK (ANDROID_HOME)
│  ├─ cmdline-tools\latest\
│  ├─ platform-tools\
│  ├─ platforms\android-35\
│  ├─ build-tools\35.0.0\
│  ├─ ndk\26.1.10909125\
│  ├─ cmake\3.22.1\
│  ├─ emulator\
│  └─ system-images\android-35\google_apis\x86_64\
├─ studio\                # Android Studio Rabbit 3 | 2026.2.3 Patch 1 (便携版)
├─ studio-user\           # IDE 配置/缓存/插件/日志（idea.properties 已重定向）
├─ gradle\                # GRADLE_USER_HOME（依赖与构建缓存）
├─ gradle-dist\           # Gradle 8.7 发行版
├─ avd\                   # ANDROID_AVD_HOME，模拟器镜像
├─ .android\              # ANDROID_USER_HOME，adb 密钥等
├─ temp\                  # TEMP/TMP，构建临时文件
├─ downloads\             # 安装包原始文件（可删除以释放空间）
└─ projects\FlipFluid\    # 本项目源码
```

## 已设置的环境变量（用户级，永久）

| 变量 | 值 |
| --- | --- |
| `JAVA_HOME` | `D:\AppDEV\jdk` |
| `ANDROID_HOME` / `ANDROID_SDK_ROOT` | `D:\AppDEV\sdk` |
| `ANDROID_USER_HOME` | `D:\AppDEV\.android` |
| `ANDROID_AVD_HOME` | `D:\AppDEV\avd` |
| `GRADLE_USER_HOME` | `D:\AppDEV\gradle` |

另外：
- `D:\AppDEV\studio\bin\idea.properties` 中 `idea.config.path`、`idea.system.path`、
  `idea.plugins.path`、`idea.log.path` 均指向 `D:\AppDEV\studio-user\`。
- `D:\AppDEV\studio\bin\studio64.exe.vmoptions` 中 `-Djava.io.tmpdir=D:/AppDEV/temp`。
- 项目的 `gradle.properties` 中 `-Djava.io.tmpdir=D:/AppDEV/temp`。

## 打开与构建

1. 打开一个新的命令行窗口，运行 `D:\AppDEV\setup-env.bat`。
2. 直接双击 `D:\AppDEV\build-apk.bat` 构建 APK。
   产物：`D:\AppDEV\projects\FlipFluid\app\build\outputs\apk\debug\app-debug.apk`
3. 运行 `D:\AppDEV\launch-studio.bat` 启动 IDE，然后 Open 项目目录
   `D:\AppDEV\projects\FlipFluid`。

## 模拟器

已创建 AVD `FlipFluid_API35`（Pixel 7 / Android 35 / x86_64 / Google APIs）。

启动方式（先运行 `setup-env.bat`）：

```bat
cd /d D:\AppDEV
emulator -avd FlipFluid_API35
```

安装 APK：

```bat
adb install D:\AppDEV\projects\FlipFluid\app\build\outputs\apk\debug\app-debug.apk
```

> 模拟器不支持真实陀螺仪。可在模拟器 Extended controls 的 Sensors 页签里
> 修改加速度/陀螺仪数值，或直接用真机测试倾斜效果。

## 项目原理

- **FLIP（Fluid Implicit Particle）混合算法**：粒子携带速度并随流场平流；
  速度通过 MAC 交错网格做 P2G（粒子→网格）→ 施加重力 → 压力投影使速度无散
  （自由表面 SOR 迭代 60 次，上一帧压力热启动）→ G2P（网格→粒子，95% FLIP + 5% PIC）
  → 粒子平流与边界碰撞。核心代码：`app/src/main/cpp/flip_solver.cpp`（C++ / NDK）。
  压力只在流体单元求解，空气单元 p=0（自由表面），这样水堆高处底部压力大、
  会向低处摊平，而不是被压成一条线。
- **重力/陀螺仪**：`MainActivity` 用 `TYPE_ACCELEROMETER` 直接给出屏幕平面内的重力
  方向（稳定、不漂移），`TYPE_GYROSCOPE` 的角速度叠加甩动惯性力：晃动/旋转手机时
  液体会被甩向一侧。重力矢量经 JNI 传给 C++ 求解器。
- **渲染**：OpenGL ES 2.0 通过 VBO (`glGenBuffers`/`glBufferData`) 上传顶点数据，
  把粒子画成"宝石星光"：每个粒子有明亮高光核 + 四角星芒 + 宝石色，
  并沿连续的空间相位场随时间流动闪烁（`uTime` uniform），高速粒子泛白。
  着色器在 `FluidRenderer.java` 的 `VERTEX_SHADER` / `FRAGMENT_SHADER`。
- **双模式**：默认"蓝色水流"（矩形容器，重力驱动液体摊平）；**剧烈晃动手机**
  切换到"红宝石心形"——粒子被约束在心形边界内（心形隐函数
  `(x²+y²-1)³ - x²y³ ≤ 0`，沿梯度投影约束），用红宝石配色，重力大幅减弱让宝石
  铺满心形而非沉底。晃动检测用加速度计线性加速度超 6.5 m/s² + 1.5 秒冷却 +
  2.5 秒启动保护（避免开机传感器跳变误触发）。重力、心形数学在 `flip_solver.cpp`，
  模式切换在 `MainActivity`，配色在着色器的 `uMode`。

## 已修复的问题（小米 14 / 澎湃 OS 4 / Android 17）

1. **启动闪退（SIGSEGV）**：`glVertexAttribPointer` 使用了 VBO 偏移但从未创建/绑定 VBO，
   Adreno 驱动从地址 0 读取导致崩溃。已改为创建真实 VBO 并每帧 `glBufferData` 上传。
2. **16KB 内存页兼容**：澎湃 OS 4 可能使用 16KB 页，原先 4KB 对齐的 `.so` 无法加载。
   CMakeLists 已加入 `-Wl,-z,max-page-size=16384`，`.so` 现为 0x4000 对齐（4KB 设备同样可用）。
3. **液体方向错误**：原先靠陀螺仪积分得到的倾角会漂移（平放时漂到 -150°），把液体推到
   顶部。已改用加速度计直接定重力方向，陀螺仪只负责甩动惯性。
4. **着色器健壮性**：加入编译/链接状态检查；修正 `smoothstep` 参数顺序（edge0 < edge1）。
5. **液体汇聚成一条线**：旧的压力投影把整个网格当成封闭满容器（全 Neumann 边界 +
   30 次 Jacobi），静水压力建不起来，重力持续把粒子压到底部一条细线。已改为：
   - 按粒子标记流体单元并做一次膨胀，保证压力区域连通；
   - 压力只在流体单元求解，空气单元 p=0（自由表面 Dirichlet 边界）；
   - 重力只施加在邻接流体的面上；
   - 改用 SOR（ω=1.7）迭代 60 次 + 上一帧压力热启动，收敛更快。
   现在液体能正确摊平成水洼，倾斜时整体流动。
6. **粒子半径过大**：`pointSize` 系数从 2.6 降到 0.87（约 1/3），粒子点更精细。
7. **越晃粒子越多 / 体积不稳定**：粒子总数固定为 4200，但 FLIP 粒子会被流场冲散或压扁，
   导致占据空间忽大忽小（晃动铺满全屏、静置塌成薄层）。已加入"位置密度松弛"
   （`relaxParticles()`）：统计每格粒子数，把过密格子的粒子推向较空的邻居，
   维持约 4 个/格；配合膨胀撑起静水水位、速度上限 6 格/帧、阻尼 0.99，
   以及降低陀螺仪惯性系数。现在水位稳定在约屏幕 45%，长时间不增长也不塌缩。
8. **重置按钮被导航条遮挡**：关闭 `windowFullscreen`，在 `MainActivity` 中监听
   `WindowInsets`，把状态文字和按钮移入安全区，画布仍全屏铺满。
9. **粒子外观单调**：着色器改为宝石星光效果（高光核 + 四角星芒 + 宝石渐变
   + 随时间流动闪烁），物理求解不变。
10. **心形模式粒子坍缩**：心形下半是尖点，重力会把粒子全挤到尖端糊成一团；
    且初始梯度投影用牛顿步 `f/|grad|²` 在尖点处梯度趋零会爆炸。已改为固定小步长
    的梯度下降投影 + 心形模式下重力减弱到 0.012 + 初始粒子撒满整个心形，
    现在红宝石粒子稳定铺满心形轮廓。启动时加速度计从 0 跳到 9.8 会误触发晃动，
    已用"首个样本只初始化滤波器 + 2.5 秒启动保护"修正。
11. **心形被拉成长条**：渲染器把 48×72 网格直接铺满竖屏视口，世界坐标里接近
    正方形的心形被纵向拉伸。已通过 JNI 把屏幕宽高比 `W/H` 传给求解器
    （`nativeSetAspect` / `onSurfaceChanged`），心形 Y 向缩放改为
    `scaleY = scaleX · (W/H) · (GRID_Y/GRID_X)`，使一个世界单位在屏幕 X/Y 上
    等长，心形在屏幕上呈自然比例。切换模式或横竖屏变化时会按新比例重新撒点。

## 可调参数

- `FluidRenderer.java`：`GRID_X` / `GRID_Y`（网格分辨率）、`PARTICLES`（粒子数）、
  `forceScale`（重力强度）、`pointSize` 系数（0.87，粒子半径）。降低这些值可在低端设备或模拟器上提升帧率。
- `flip_solver.cpp`：`m_flipRatio`（FLIP/PIC 混合比例，现 0.82）、`project(60)` 的迭代次数、
  `omega`（SOR 松弛因子，1.7）、`relaxParticles()` 里的 `target`（每格目标粒子数，4）、
  `maxSpeed`（速度上限，6）。

## 空间说明

`D:\AppDEV` 总占用约 13 GB（含原始安装包）。删除 `D:\AppDEV\downloads` 下的 zip 可释放约 2.6 GB。
