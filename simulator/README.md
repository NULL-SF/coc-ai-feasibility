# 固定版本原生模拟器

宿主C/Java源代码在src/，依赖版本与构建支持包校验值在build-support-manifest.json。执行 `tools/build_delivery_simulator.py` 可构建本项目宿主；原版libg来自固定APK，不能由本项目源码重新编译。完整说明见 [SIMULATOR_BUILD](../docs/SIMULATOR_BUILD.md)。
