# 模型与模拟器交付附件

最终交付由源码、模型检查点、原生模拟器和 Android 开发环境四部分组成。大型二进制保存在 `artifacts/corrected-v2-20261129/`，不进入普通 Git 历史。源码上传目录是 `github-ready/`。

| 附件 | 内容 |
|---|---|
| model-weights.tar.gz | policy.pt（batch 960）与 training-final.pt（batch 1024），以及 model-config.json |
| simulator-runtime.tar.gz | 实际训练使用的 CPU/Bionic 原版引擎、原生库、完整 APK、Frida、输入表和运行资源 |
| android-development.tar.gz | CocReference/CocTrain0 整机镜像、SDK、NDK、原版 APK 和 Android host 工具 |

两份模型检查点均含全部 187 个模型状态张量、架构配置、优化器状态及 Python/Torch/CUDA 随机状态。选用权重与最终训练状态分别保存，不能混用它们的验证成绩。

## 恢复

将附件和 SHA256SUMS 下载到新克隆仓库根目录，然后执行：

```bash
sha256sum -c SHA256SUMS
tar -xzf model-weights.tar.gz
tar -xzf simulator-runtime.tar.gz
python tools/setup_delivery_links.py --assets-root simulator-assets
python releases/current/verify.py
```

Android 展示/开发环境另行解压 `android-development.tar.gz`。它恢复到 `android-runtime/`、`apk-samples/`；如果前一步已建立同名资源链接，先将 Android 包解压到独立目录，并将该目录的 android-runtime/{avd,sdk,ndk} 合并到 simulator-assets/android-runtime/，避免覆盖链接。设置 ANDROID_HOME 指向 sdk、ANDROID_AVD_HOME 指向 avd。迁移机器后运行 `python tools/restore_android_delivery.py --android-root /path/to/android-runtime` 修正 AVD 配置中的旧绝对路径。旧 *.lock 为临时锁，不归档。ADB 私钥位于项目外，不随包复制。

需要 Linux x86_64 和相应 Python/系统依赖；本包不包含 Linux 宿主操作系统。归档保存原始二进制，不重编译或替换引擎。

## 校验范围

原生模拟器已经通过重置和连续推进 4 tick 检查。CPU/Bionic 包逐文件校验了 5972 个普通文件，归档整体 SHA256 一致。模型严格加载通过。Android 包完成后检查 gzip/tar 完整性及整体 SHA256；独立恢复目录中的 KVM 开机、原生浏览器画面和交互、布阵编辑器均已通过验收。

详细记录见附件中的 bundle-manifest.json、android-development-manifest.json、archive-verification.json、checkpoint-content-verification.json、simulator-smoke-verification.json 和 SHA256SUMS。

GitHub Release 单附件超过平台限制时需分卷上传；所有原生资源的公开发布权限需在选择仓库公开性和附件范围时确认。当前仅本地归档，未上传。

Android 包另提供 5 个上传分卷，每卷最多 1900 MiB。下载分卷后先执行 `cat android-development.tar.gz.part* > android-development.tar.gz`，再运行完整包 SHA256 校验。SHA256SUMS 同时列出分卷和完整包；请先重组完整包，所有文件齐全后再执行全表校验。

新增附件：`simulator-build-support.tar.gz`（R8及Android编译stubs）用于源码构建；`dataset-source-original.zip`保留上游ZIP。完整解压数据已经纳入Git，正常数据构建不需要额外ZIP。详见DATASET_BUILD.md和SIMULATOR_BUILD.md。
