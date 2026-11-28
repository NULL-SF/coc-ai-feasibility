# 模拟器组成、构建与验证

项目的战斗逻辑来自**固定版本原版APK中的libg.so**，不是Python重写的战斗规则。源码仓库包含协议、观测、输入投影、OS宿主及可视化适配代码。原版游戏库没有随项目获得可重编译的源代码，因此“构建模拟器”指构建我们的宿主/桥接组件、提取原版库资源并装配运行环境，不能声称从源码重新编译了游戏引擎。

## 组件和固定版本

| 组件 | 来源 / 作用 |
|---|---|
| 原版引擎 | 国际服18.647.5 APK中的x86_64 libg及配套原生库 |
| 数据与画面资源 | 固定18.647.3资源表、CSV、场景/纹理/动画等；原文件与哈希在附件manifest |
| CPU/Bionic | Linux用户/网络命名空间内使用Android Bionic加载原版库，无ART画面宿主；训练默认使用 |
| Android/ART | Android30 x86_64 AVD；原版Stage/GLES输出画面，浏览器显示读回的视频/JPEG |
| 桥接 | Frida17.26.2；调用原生命令、推进函数并读取状态 |
| 构建工具 | NDK r26d，Android API stubs，R8 8.3.37，含javac/java的JDK；实际编译验证使用JDK21 |

OS平台适配只处理Android上下文、窗口、图像编码、文件偏好和第三方SDK等边界，不把它们替换成自制战斗函数。完整客户端等价性不在本项目验收声明中；具体适配与原版行为边界保留在FIDELITY_AUDIT.md及原生源码注释。

## 先恢复可运行环境

最短路径是恢复已经验收的二进制/资源，而不是在每台训练机上重新恢复逆向过程：

```bash
tar -xzf model-weights.tar.gz
tar -xzf simulator-runtime.tar.gz
.venv/bin/python tools/setup_delivery_links.py --assets-root simulator-assets
.venv/bin/python tools/check_delivery_environment.py
.venv/bin/python tools/verify_delivery_end_to_end.py
```

CPU/Bionic包含完整APK、解包原生库、Bionic文件系统、资源、Frida和已构建宿主；不需要启动Android整机。Android AVD、SDK/NDK在独立android-development包，按QUICKSTART解压到simulator-assets并修正AVD路径；需要KVM权限。

## 从源码构建宿主

`simulator/src/`是Git中的实际C/Java源码，包括native/render/ART host、Bionic component/gadget、OfflineBattleHost及平台Java适配器。该目录不依赖原作者机器上的PyCharm安装路径。历史build_art_component.py等保留原稿；新机器使用下面的统一工具。

恢复 Android SDK/NDK后，再解压构建支持包：

```bash
tar -xzf simulator-build-support.tar.gz
.venv/bin/python tools/build_delivery_simulator.py \
  --assets-root simulator-assets \
  --java-home /path/to/jdk \
  --output runs/simulator-build
```

也可设置JAVA_HOME或让javac/java位于PATH。输出目录必须不存在。工具依次：

1. 用NDK x86_64 Android26 clang构建android_native_host、host_component、gadget_component。
2. 构建Android原生窗口宿主android_render_host及JNI库liboffline_art_host.so，链接dl、mediandk、android。
3. 用Android API stubs将OfflineBattleHost及平台Java源码编译为Java8字节码。
4. 用固定R8的D8转为min-api26的classes.dex。
5. 检查ELF/DEX签名，保存所有命令、源码哈希和产物哈希到build-manifest.json。

该构建已执行成功，见 `docs/evidence/simulator-source-build.json`。它只写新目录，不替换运行资源、不部署、不改游戏库。不同编译器/路径可能产生不同字节；验收分别记录已发布二进制哈希和本次构建产物哈希，不伪称bit-for-bit复刻原库。

## 装配原版库、资源与Bionic

已有源码之外的输入都需固定版本并保留来源/校验值。优先用本次归档的APK、AVD和资源；不下载“最新版”替换固定库。

- 原版APK解包 `lib/x86_64/` 到 `apk-samples/extracted/international-18.647.5/`。APK字节哈希和每份运行资源哈希在bundle-manifest中，提取后核对；不修改libg机器码。
- APK内及固定资源包中的文件按原始相对路径装入android-runtime/reference-assets。逻辑表/decoded-assets及resource-table-order.json等分析输入放native-engine-research/international-18.647.5；训练和观测同时依赖这些版本，不能仅复制一个libg.so。
- CPU/Bionic根中的system及apex/com.android.runtime、apex/com.android.art来自对应Android整机；extra/lib64中保留libstatspull、libstatssocket及Frida gadget/config等补充依赖。properties来自该整机的/dev/__properties__。这是固定Android运行依赖，不是Linux宿主libc。
- 需要从AVD重新提取时，用同版本SDK启动AVD、adb root后pull相应目录。`tools/probe_host_bionic.py`会通过实际加载错误查找缺失库并从该guest拉取lib64依赖，直到原版静态初始化返回；它不是下载器，也不替换缺失库实现。复制后按发布manifest逐文件校验。
- bwrap挂载system/apex/extra、APK库和资源；为各worker单独创建IPC目录。Frida server运行于隔离网络命名空间，宿主通过nsenter relay连接；详见tools/probe_host_bionic.py和host_bionic_service.py。

要装配新编译的宿主，应先停止使用对应资源的所有组件：将android_native_host/host_component/gadget_component放到指定runtime目录；ART的liboffline_art_host.so与classes.dex通过adb push到 `/data/local/tmp/coc-native/`，先写.next再原子mv，避免截断仍被进程映射的文件。SDK30的AVD内还需安装固定APK，并保留/data/local/tmp/coc-native/lib和assets。正常交付恢复无需重复这些手工步骤。

活动APK打包的历史源码在simulator/src/activity-host及native-engine-research/build_activity_component.py，额外依赖aapt、apksigner和本地研究签名。它是可选Android展示宿主，不是训练或已验收浏览器服务的必需组件；项目不将本地研究签名当成原版官方签名。

## 原版交互、训练与观察

HeadlessBattle对每个原生tick执行原版推进函数；动作使用统一原生命令队列，命令返回码决定是否执行成功。状态由原生对象/快照读出，回放保存实际指令与时序。无渲染训练不会每步画图，展示使用独立ART场景，不能向已经无渲染运行的任意PID临时补接renderer。

浏览器服务为native-engine-research/serve_original_battle.py，页面为frontend，静态链接在visualization。原版编辑器有独立会话，必须经过原生Save/Cancel确认才能导出已提交阵型；旧44格坐标的+3转换只在原版版本迁移时发生一次。

已完成恢复后的KVM开机、1280×720原版画面、浏览器点卡/部署、原生命令成功反馈、暂停/单步，以及编辑器输入、取消、视角与阵型导出一致性。脚本分别为verify_delivery_pages.py、verify_delivery_android.py、verify_delivery_editor.py；全部命令与平台要求见 [QUICKSTART](QUICKSTART.md)。
