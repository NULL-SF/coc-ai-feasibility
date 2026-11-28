# 新机器恢复与运行

本文是命令速查。第一次接触本项目，请按 [从零开始教程](GETTING_STARTED.md) 连续操作；真实原生画面与鼠标操作请按 [Android 首次启动](ANDROID_FIRST_RUN.md)。教程包含本页省略的下载、解释器安装、预期输出和故障处理。

支持入口是固定模型加载、选配与原版引擎对战、继续训练及 Android 交互界面。历史研究脚本保留供查阅，不作为逐个可运行的产品入口。

## 环境

本次恢复检查使用 Ubuntu 22.04 x86_64、Python 3.11。其他操作系统尚未验证。原生引擎依赖 Linux 用户/网络命名空间，不支持直接在 Windows/macOS 执行。

```bash
sudo apt-get update
sudo apt-get install -y python3.11-venv bubblewrap util-linux tar gzip libgl1 libegl1 libnss3 libx11-6 libxcb1 libxkbcommon0 acl
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-training.txt
```

如果发行版不提供 python3.11-venv，使用 [从零开始教程](GETTING_STARTED.md) 中的 uv 安装方式创建 Python 3.11 环境。系统需允许当前用户创建用户及网络命名空间；检查工具会报告实际错误。仅 CPU 推理可以使用对应版本的 CPU PyTorch，当前严格复核采用上述 CUDA 构建在 CPU 上执行。GPU 训练另需与该 CUDA 构建兼容的 NVIDIA 驱动。

## 获取并恢复附件

从 [GitHub Release](https://github.com/NULL-SF/coc-ai-feasibility/releases/tag/corrected-v2-20261129) 下载附件。克隆源码后，在仓库根目录放入模型包、训练模拟器包和 SHA256SUMS。Android 包仅交互界面需要。先根据清单检查已下载附件的 SHA256。

```bash
tar -xzf model-weights.tar.gz
tar -xzf simulator-runtime.tar.gz
.venv/bin/python tools/setup_delivery_links.py --assets-root simulator-assets
.venv/bin/python tools/check_delivery_environment.py
.venv/bin/python releases/current/verify.py
.venv/bin/python tools/verify_delivery_end_to_end.py
```

最后一项使用小场景，完成模型选配和前四次战斗决策，随后原生引擎无额外命令推进到终局，再检查概率回放、反向传播及一次内存中的优化器更新；不会覆盖检查点或创建训练实验。报告在 runs/delivery-end-to-end.json。这用于检查安装和接口，不用于报告模型成绩。

## 训练

```bash
.venv/bin/python releases/current/train.py --output runs/my-training --devices cuda:0 --print-command
```

去掉 --print-command 才开始训练。--resume 指向检查点则恢复训练，否则从头训练。单卡需要足够显存，未做最低显存承诺；--workers 控制并行采样数量。原实验设备布局可用 `--devices cuda:0 cuda:1 cuda:3 cuda:4` 重现，所有卡的 microbatch 均为 32。GPU 编号相对于 CUDA_VISIBLE_DEVICES。模型结构、损失和计算精度未改动，交付包装层允许配置本机设备。

## Android 交互界面

将 Android 分卷按顺序拼接后检查完整包 SHA256：

```bash
cat android-development.tar.gz.part* > android-development.tar.gz
tar -xzf android-development.tar.gz -C simulator-assets
.venv/bin/python tools/restore_android_delivery.py --android-root simulator-assets/android-runtime
.venv/bin/python -m pip install -r requirements-tools.txt
export ANDROID_HOME="$PWD/simulator-assets/android-runtime/sdk"
export ANDROID_AVD_HOME="$PWD/simulator-assets/android-runtime/avd"
"$ANDROID_HOME/emulator/emulator" -avd CocReference -ports 5580,5581 -no-window -no-audio -no-snapshot -accel on -gpu swiftshader_indirect -feature -Vulkan
```

该命令在前台运行模拟器。另开终端设置同样环境变量，等待开机后执行以下步骤（要求当前用户具有 KVM 权限；加入 kvm 组后需重新登录）：

```bash
"$ANDROID_HOME/platform-tools/adb" -s emulator-5580 wait-for-device
"$ANDROID_HOME/platform-tools/adb" -s emulator-5580 root
"$ANDROID_HOME/platform-tools/adb" -s emulator-5580 wait-for-device
"$ANDROID_HOME/platform-tools/adb" -s emulator-5580 push android-runtime/downloads/frida-server-17.26.2-android-x86_64 /data/local/tmp/coc-delivery-frida
"$ANDROID_HOME/platform-tools/adb" -s emulator-5580 shell chmod 755 /data/local/tmp/coc-delivery-frida
"$ANDROID_HOME/platform-tools/adb" -s emulator-5580 shell '/data/local/tmp/coc-delivery-frida -D -l 127.0.0.1:27042'
"$ANDROID_HOME/platform-tools/adb" -s emulator-5580 forward tcp:27043 tcp:27042
.venv/bin/python native-engine-research/serve_original_battle.py --port 8766
```

访问 http://127.0.0.1:8766/ 。如果归档 VM 内已有 Frida 服务，请复用已有进程，不重复启动。该流程已通过恢复验收：Android 开机、原生画面、浏览器部署、暂停/单步及原版布阵均正常。若无 KVM 权限，可由管理员执行 `sudo setfacl -m u:"$(id -un)":rw /dev/kvm` 给当前用户授权。软件 VM 不作为支持路径。Android 依赖 /dev/kvm 访问权限和可用端口 5580/5581、27043、8766。仅训练使用 CPU/Bionic，无需启动 Android VM。

模型与大型附件清单见 [完整归档说明](SIMULATOR_AND_MODEL_ARCHIVE.md)。源码单独 git clone 后仍需安装依赖和恢复附件。


## 训练监控

默认 `visualization/unified-training-data` 显示已完成的修正 V2 交付基线快照。启动新的 train.py 后，会在 runs/current-unified-run.json 写入该次训练的路径和 PID；另开终端运行：

```bash
.venv/bin/python tools/monitor_unified.py
.venv/bin/python -m http.server 9000 --bind 127.0.0.1 --directory visualization
```

访问 http://127.0.0.1:9000/unified-training.html 。监控不依赖 Android 界面服务，不启动训练或修改检查点。浏览器验收需先执行 `.venv/bin/python -m playwright install chromium`，再用 tools/verify_delivery_pages.py 检查页面。

## GPU 小规模验收

```bash
.venv/bin/python tools/verify_delivery_gpu.py --devices cuda:0 cuda:1 --output runs/my-gpu-acceptance
```

该命令仅用两局小场景和四次 PPO 更新，测试实际采样进程、GPU 学习、保存及精确加载。输出目录必须不存在，交付权重不会被覆盖。本次恢复验收已通过此项。

Android 服务运行后，使用 `tools/verify_delivery_android.py` 和 `tools/verify_delivery_editor.py` 分别复核战斗交互与布阵；浏览器页面可用 `tools/verify_delivery_pages.py --require-native` 复核首帧。各工具支持 --url 指定服务地址。
