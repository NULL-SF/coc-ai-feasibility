# 第一次启动真实战斗与布阵界面

这份教程用于“我要在浏览器看到真实游戏画面，并用鼠标部署部队和编辑阵型”。如果只想加载模型或训练，不需要启动 Android。

请先完成 [从零开始教程](GETTING_STARTED.md) 的第二部分：创建 `.venv`、安装依赖、恢复两个核心附件，并通过环境检查。下面命令仍在同一个仓库根目录执行。

## 启动之后会得到什么

你的 Linux 主机运行一台归档的 Android 虚拟机，虚拟机内运行原版游戏画面；Python 服务把画面与控制连接到浏览器。

```text
浏览器（部署、暂停、单步、布阵）
              ↕
本机 Python 服务 :8766
              ↕
Android 虚拟机 / 原版游戏进程
```

这不是项目展示页的截图切换。也不是启动后就自动调用最终模型打一场完整对战；手动操作、历史回放、AI 训练是不同入口。已有回放列表包含历史模型，不能把它们的表现当成交付模型的成绩。

## 1. 主机要求

- 已验收系统：Ubuntu 22.04 x86_64。
- Linux 主机必须能访问 `/dev/kvm`。云服务器、容器或嵌套虚拟机不一定提供它。
- 不需要为了显示界面先启动模型训练。
- Android 五个分卷总计下载约 8.07 GB，拼接会再生成一份约 8.07 GB 压缩包，随后还要解压整机与 SDK/NDK。建议在核心环境之外再预留 40 GB 空闲空间，解压前用 `df -h .` 检查。

检查 KVM：

```bash
ls -l /dev/kvm
test -r /dev/kvm && test -w /dev/kvm && echo 'KVM access OK'
```

应看到 `KVM access OK`。如果设备存在但无权限，可以由管理员在主机执行：

```bash
sudo setfacl -m u:"$(id -un)":rw /dev/kvm
```

这只给当前用户访问该设备的权限。若 `/dev/kvm` 根本不存在，应先让主机/虚拟化平台提供硬件虚拟化支持。此次交付没有将无 KVM 的软件启动作为支持路径。

## 2. 下载 Android 的五个分卷

在 [Release 的 Assets](https://github.com/NULL-SF/coc-ai-feasibility/releases/tag/corrected-v2-20261129) 中下载下面**全部五个文件**，放入仓库根目录：

```text
android-development.tar.gz.part000
android-development.tar.gz.part001
android-development.tar.gz.part002
android-development.tar.gz.part003
android-development.tar.gz.part004
```

文件名不能缺卷，也不要被浏览器改成带 `(1)` 的重复文件名。前四卷各约 1.99 GB，最后一卷较小，这是正常的。

`SHA256SUMS` 已在前面核心安装时下载。先检查分卷：

```bash
sha256sum --ignore-missing -c SHA256SUMS
```

应看到五个 part 文件全部校验成功；未下载完整包时，校验工具会跳过完整包那一项。然后按顺序拼接：

```bash
cat android-development.tar.gz.part000 android-development.tar.gz.part001 \
  android-development.tar.gz.part002 android-development.tar.gz.part003 \
  android-development.tar.gz.part004 > android-development.tar.gz
sha256sum --ignore-missing -c SHA256SUMS
```

这一次还应看到 `android-development.tar.gz: OK`。失败则先检查缺卷、文件名和下载完整性，不继续解压。

## 3. 恢复整机和界面依赖

```bash
tar -xzf android-development.tar.gz -C simulator-assets
.venv/bin/python tools/restore_android_delivery.py --android-root simulator-assets/android-runtime
.venv/bin/python -m pip install -r requirements-tools.txt
```

第一条可能需要一段时间，成功时通常没有输出。第二条把归档里的旧机器路径改成你当前的路径，输出中的 `emulator_started` 为 false 是正常的：它只修复配置，还没开机。

不要把 Android 包直接解压到已建立资源链接的仓库顶层；这里统一解压到 `simulator-assets/`，与核心模拟器资源合并。

## 4. 终端 A：启动虚拟机，保持运行

在仓库根目录执行：

```bash
export ANDROID_HOME="$PWD/simulator-assets/android-runtime/sdk"
export ANDROID_AVD_HOME="$PWD/simulator-assets/android-runtime/avd"
"$ANDROID_HOME/emulator/emulator" -avd CocReference -ports 5580,5581 \
  -no-window -no-audio -no-snapshot -accel on \
  -gpu swiftshader_indirect -feature -Vulkan
```

这条命令会持续输出日志，**不要等待它退出再进行下一步**。`-no-window` 表示不打开 Android 桌面窗口；稍后通过浏览器查看原版画面。

## 5. 终端 B：等待开机并接通服务

另开终端，先 `cd` 进入同一个仓库根目录，再执行以下整段命令。环境变量属于终端，所以新终端需要重新设置。

```bash
export ANDROID_HOME="$PWD/simulator-assets/android-runtime/sdk"
export ANDROID_AVD_HOME="$PWD/simulator-assets/android-runtime/avd"
export PATH="$ANDROID_HOME/platform-tools:$PATH"
adb -s emulator-5580 wait-for-device
```

`wait-for-device` 返回只代表设备连接，不一定完成开机。继续执行：

```bash
until [ "$(adb -s emulator-5580 shell getprop sys.boot_completed | tr -d '\r')" = "1" ]; do
  sleep 2
done
adb -s emulator-5580 root
adb -s emulator-5580 wait-for-device
```

开机完成后循环会退出，返回终端提示符。如果长时间没有完成，查看终端 A 日志；按 Ctrl+C 可以停止等待。

接着安装用于连接原版进程的 Frida 服务。Frida 是本项目的原生进程通信桥，不是 AI 模型：

```bash
adb -s emulator-5580 push android-runtime/downloads/frida-server-17.26.2-android-x86_64 \
  /data/local/tmp/coc-delivery-frida
adb -s emulator-5580 shell chmod 755 /data/local/tmp/coc-delivery-frida
adb -s emulator-5580 shell 'ps -A | grep -i frida'
```

如果最后一条已经列出正在运行的 Frida 服务，复用已有服务。**没有现成服务时**，执行：

```bash
adb -s emulator-5580 shell '/data/local/tmp/coc-delivery-frida -D -l 127.0.0.1:27042'
```

然后接通本机端口并启动界面服务：

```bash
adb -s emulator-5580 forward tcp:27043 tcp:27042
.venv/bin/python native-engine-research/serve_original_battle.py --port 8766
```

第二条同样需要保持运行。终端 A 是虚拟机，终端 B 是界面服务。

## 6. 浏览器：创建并操作战斗

在同一台电脑打开 **http://127.0.0.1:8766/** 。如果服务运行在远程机器，在你自己的电脑另开终端执行 `ssh -L 8766:127.0.0.1:8766 user@host`，再用本机浏览器打开该地址。

页面首次加载需要初始化原版进程。成功后应显示原生战场与下方部队栏，而不是空白图像或持续报错。

建议按这个顺序体验：

1. 在侧栏选择进攻、防守大本营，点击“创建所选本数战场”。
2. 如果需要改变兵种、法术、英雄等，进入“配置进攻部队、法术与英雄”；防守和阵型使用对应的配置/布阵入口。
3. 点击画面下方的一张部队卡，再点击战场的合法部署位置。画面中应出现部署后的单位。
4. 使用“开始推进”“暂停”“单步”控制时间，观察原生战斗继续进行。暂停后点击一次单步，应只推进一步。
5. 通过“配置防守与援军、导入阵型、原版布阵”进入布阵流程，可编辑并导出阵型。

按钮文案以页面实际显示为准。截图可在 [运行验收记录](CLEAN_RESTORE_VERIFICATION.md) 中对照查看。技能和法术等控制由原版当前状态决定，并非任何时候点击都会合法生效。

## 7. 停止和下次重开

在终端 B 按 Ctrl+C 关闭界面服务，再在终端 A 按 Ctrl+C 关闭 Android 虚拟机。关闭浏览器本身不会停止这两个进程。

下次使用不用重新下载、拼接、解压或安装依赖。从“终端 A”开始，重做开机、连接与服务启动即可；Frida 若已在运行就复用。不要同时启动两台使用相同 AVD 和端口的虚拟机。

## 常见问题

| 现象 | 处理 |
|---|---|
| `Permission denied` 或 KVM 不可用 | 回到步骤 1，确认主机提供 /dev/kvm 且当前用户可读写 |
| 找不到 `CocReference` | 确认五卷完整解压、运行了路径修复、且设置了 ANDROID_AVD_HOME |
| `adb` 找不到或连错设备 | 在当前终端重新设置 PATH，命令中指定 `-s emulator-5580` |
| 一直等待开机 | 看终端 A 的启动错误；确认硬件加速、磁盘空间及没有重复 AVD 进程 |
| `Address already in use` | 已有相同端口的进程；先确认是否就是之前的虚拟机/服务，避免再启动一份 |
| Frida 提示端口已占用 | 检查是否已有 Frida 服务，复用它；不要连续启动多个服务 |
| 浏览器无连接 | 先确认 A、B 两个终端仍在运行；远程访问要有 SSH 转发 |
| 页面有加载错误但 HTTP 能访问 | 查看终端 B 的原生进程/Frida 错误，网页能打开不等于引擎初始化完成 |
| 点击截图没有反应 | 确认访问的是 8766 原生页面，而不是 8080 静态展示页 |

浏览器自动化验收工具为 `tools/verify_delivery_android.py`、`tools/verify_delivery_editor.py`，需要另安装 Playwright 的 Chromium。它们供复核交付使用，不是首次手动操作必须执行的步骤。
