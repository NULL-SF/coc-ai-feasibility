# 原版渲染组件进展

固定国际服 APK 18.647.5，原始 `libg.so`；组件运行于 Android/Bionic、GLES 3；当前以第二张 RTX 4090 进行硬件渲染，历史验证曾使用 SwiftShader。宿主只创建 ImageReader/ANativeWindow、加载共享库，不绘制游戏图元。

## 2026-11-13 渲染内存修正

Android 3 GB 内存环境曾因原生进程持续增长而被内核 OOM 终止。现补接原版 GPU 上下文每帧资源回收 `11cb340 / 11cb360`，覆盖原版 Stage 绘制与读回提交；固定 TH11 场景追加 1,200 帧后 RSS 保持约 528 MB，交换占用为零。此项不改变逻辑步进和观测保留。详情见 [RENDER_MEMORY_FIX.md](RENDER_MEMORY_FIX.md)。

## 2026-11-13 HUD 与相机修正

左上角残留的建筑操作按钮来自漏接的 HUD +0x130 面板更新；现调用原版 `88e4b0`，由原版决定战斗中的可见性。两侧硬切由宿主的过小全图缩放及相机强制恢复造成；已移除强制恢复，相机请求经过原版 `8f0cd0` 约束。网页“最广视角”遵守原版缩放范围，不再承诺整张地图完整装入一屏。证据与仍存在的宿主适配见 [UI_FIDELITY_AUDIT.md](UI_FIDELITY_AUDIT.md)。

## 当前入口：完整最小进攻的原版画面

VS Code / Cursor Remote SSH 的“端口”面板转发 **8766**，在本地浏览器打开 `http://127.0.0.1:8766/`。这是实际原版场景的 GPU 读回，支持点击下兵、指定坐标、暂停、逐步、不同阵型/兵种/等级/法术配置和状态导出。旧 8765 服务及可执行入口已停用并归档；只需转发 8766。归档与 SSH 验证见 `docs/FORWARDING.md`。

目前服务由 `coc-original-battle.service` 用户服务维持。Android 参考环境必须已启动，原版资源已部署，Frida 回环连接及 ADB 转发已就绪：

```sh
systemctl --user status coc-original-battle.service
.venv/bin/python native-engine-research/serve_original_battle.py --port 8766
```

不要在用户服务占用端口时再次启动同端口实例。

当前已连接原版 visual GameMode 构造 `bf0390`、进入场景 `bf3270`、相机/场景变换 `bf9be0`、显示对象更新 `8212a0 / 837ef0 / 8211e0`、粒子 `7e3bd0`、相机时间更新 `8f0cd0`、Stage 场景树遍历 `10f7040` 和原版 GLES pass。逻辑 tick 仍执行 `102eb00`。浏览器不实现索敌、寻路、伤害或角色绘制。点击位置使用原版 `8f42e0` 的投影和当前原版场景变换反算，不另外写一套游戏坐标规则。

干净进程的基线对局运行到 100% 摧毁，881 个提取状态帧及原版校验和全部等于历史无渲染组件轨迹。期间采样 221 张实际 GPU 画面，生成 `render-assets/visual-baseline/battle.mp4`，网页也可播放。记录见 `native-visual-baseline-verification.json`、`native-visual-baseline-frames.json.gz`。这是组件之间的状态对比，**不是完整官方客户端的逐帧像素对照**。

浏览器实际点击连续部署 3 个单位，3 条原版命令返回 0，3 个原版角色显示对象被创建，验证记录为 `original-browser-verification.json`。显示对象的移动、攻击、血条、废墟和墓碑已在最小进攻中出图；更广的视觉组合验证结果写入 `visual-matrix/`，只以实际完成的报告为准。

截图审查发现过一次重要宿主错误：显示对象更新的第一个浮点参数应为速度乘以实际帧增量（原版 `bf7ce8`），而非速度本身；并补齐了原版粒子和相机更新时间入口。当前每个原生 16 ms tick 传入的两个时间参数均为 0.016 秒。早期 48 场状态对比仍有效，但动画时序无效，已完整移至 `visual-matrix-pre-timing-fix/`，不作为当前渲染验收。`original-render-timing-correction.json` 记录调用依据和狂暴药水投掷、范围光效实际 GPU 图像。

原版字体引擎 `10ed090 / 1094a00`、atlas `10998e0` 和两份原版 TTF 已接通。atlas 尺寸按原版 `bff7f0` 的设备能力/内存分支计算，本机为 4096；没有用宿主字体绘字。原版数字和部署提示已实际显示。

## 宿主适配与证据边界

- ART 宿主调用真实 JavaVM / Android Context。原签名客户端及原版辅助 Java 类的独立启动失败仍保留记录；没有因此宣称完整客户端已成功启动。
- `offline-platform/` 包含明确的组件适配：真实系统内存、Android ID、版本和语言查询；隔离的本地配置文件；无 Activity 窗口的 keepScreenOn 日志；Zendesk 明确触发失败回调；Helpshift 明确不可用，不发送外部消息。这些类不是 APK 的原版 Java 实现。
- 应用场景图中，原版只以内联指令初始化的容器/引用按 `6407ea..64083e`、`640590..64062b`、`6406f7` 装配；其余对象调用完整原版构造函数。未替换战斗、寻路、动画或绘制算法。
- 资源使用原版 POSIX backend 和完整原版 SC/SCTX/shader 文件，区别于官方应用的 AssetManager。
- 使用只读观察 hook 获取原版命令返回值和缺失资源路径；不替换原版返回值。原始 APK / libg 文件保持不变。
- 原版字体已加载，但部分官方界面更新依赖仍未齐全。完整 HUD 更新 `8956c0` 在独立探针访问 0x20 失败，未加入生产链路，见 `original-font-hud-probe.json`。帧传输 JPEG 有压缩；PNG 证据由真实 RGBA 读回编码。没有官方客户端图像基准，不能宣称 100% 视觉一致。
- 重置使用新 ART 进程。原版进程内 teardown 尚未验证。连续 64 帧 GPU draw/readback 已通过；已修正输出目标复用和原版 libc++ shared owner 释放，长时间与全部组合稳定性仍需按报告判断。

## 观看性能与验收

目标与当前缺口见 [REQUIREMENTS.md](REQUIREMENTS.md)。不能将有限场景的组件状态一致性解释为全官方客户端一致性。

当前网页链路使用独立的原生 JPEG 传输编码线程，直接压缩原版 GPU 像素副本，避免 Java 数组和 Bitmap 的重复复制；这是宿主图像编码，不生成游戏画面。原始 RGBA/PNG 证据入口仍保留。实时播放由服务端时钟推进，使用持续 MJPEG 响应传输最新画面；状态以独立低频请求读取，下兵与暂停不再驱动出帧。单步仍可在响应中携带 JPEG。慢连接不积压历史画面，只发送可取得的最新画面。

`native_visual_stepper.py` 只批量调用既有原版命令工厂、JSON 装载、队列、逻辑 tick 和显示对象更新入口。每个 tick 仍按 0.016 秒更新，保存每一步状态和校验和；位置取整仍使用 Python round，保持旧接口语义。服务端依据实际时钟以 1–12 个 tick 的批次推进并保留每步状态，网页显示服务端出帧和模拟时间倍率；暂停和单步独立控制。

性能改动独立回归：`verify_visual_optimization.py`，报告位于 `android-runtime/visual-optimization-validation.json`。历史 48 场报告保留原版本的证据范围，不直接视为本次优化代码的全量验收。较低分辨率目标实验产生裁切，已拒绝进入生产，正式输出仍为 1280×720。

## 以下为早期单素材验证记录

## 已验证

- 原版 SC6 入口 `1105920` 读取 `chr_barbarian.sc` 和原版 SCTX。
- 原版 MovieClip 工厂 `1109640`、Stage、离屏 pass、GPU command queue、纹理读回产生非透明的野蛮人图像。
- 空图的一个确定原因：着色器库没有注册 APK 中的 shader containers，原版 lookup 返回空值。使用原版整文件加载函数 `11e0490` 注册，调用依据是原版 `136cf00`，不是替换着色器。
- `register_original_shaders.py` 记录 89 个原始文件的 SHA256。此入口返回 void，不把寄存器残值解释为成功标志。
- 两个独立组件进程 2154、2272 的同一输入，原始 RGBA SHA256 均为 `56c3488f82c89799e9254cc0918b04039e6642977a8ed06def66d52f7abb840a`，有 13535 个非零 alpha 像素、6863 种 RGBA 值。后续证据文件可能由新一轮运行更新。
- PNG 仅编码真实 GPU 读回结果，并将 OpenGL 自下向上的行顺序翻转。没有重画角色。

## 限制与待处理项

- 这证明原版渲染组件能够出图；没有证明与完整官方客户端逐像素一致。
- 单素材图库自身不连接战斗；当前原版战场链路与验证范围见上文。
- 初次两次时间更新采样未改变动画帧，不据此宣称播放时序已验证。图库改用原版 `10d9720` 跳帧入口，帧数读取依据是原版更新函数使用的字段。
- 初次较长图库运行在输出 27 张图后，于下一次 draw RPC 卡住，已中断。新战场渲染器已复用目标并释放原版 shared owner，通过 64 帧连续验证；不据此抹去早期失败，也不宣称无限时长稳定。
- Android 资源访问配置为原版 POSIX backend，区别于完整客户端的 Android AssetManager。

## 复现与查看

在已启动、资源已部署的本地参考 Android 环境中：

```sh
.venv/bin/python native-engine-research/bootstrap_android_render.py
# 从 android-runtime/current-render-component.json 读取本轮 PID
.venv/bin/python native-engine-research/render_original_gallery.py PID
.venv/bin/python -m http.server 8767 --bind 127.0.0.1 --directory native-engine-research/international-18.647.5/render-assets
```

仅查看旧图库时转发 8767，打开 `http://127.0.0.1:8767/original-gallery/`。原版战斗服务使用 8766。

结果：`international-18.647.5/render-assets/original-gallery/manifest.json`、图库 HTML/PNG；单图读取证据 `android-texture-readback.json`。图库选择等级 1/5/13，以及待机方向 1、移动方向 2、攻击方向 3 的代表性组合，并非全部组合。

下兵收件、主动暂停和原版 packed 粒子资源的进一步修复与计时见 [INPUT_RESPONSIVENESS.md](INPUT_RESPONSIVENESS.md)。`original_particle_assets.py` 使用原版解析入口保留 `Deploy` 资源到本场进程结束，并在创建时确认原始状态未改变。

## 11 本大型战斗扩展

已接入完整原版 Avatar JSON 入口 `d6e410`、英雄部署 `7641/e13080`、技能构造与加载 `e2b320/e2b710`、经典装备、防守英雄旗帜、城堡援军及更多防御建筑。原版运行时特效资源管理器通过完整 `7e7b20` 构造（应用原调用 `641f35..641f44`）初始化；建筑/兵种资源路径来自包内数据和动画表。

场景不能省略关键原版字段：城堡守卫 `mode=0`、防御建筑剩余 `ammo`、英雄小屋的英雄列表和等级。字段来源与绑定见 `ROADMAP.json` 的 `extended_input_bindings`；省略字段造成的旧试运行不是本轮验收依据。

原版相机设置入口 `1091ec0` 已接入全图、缩放与连续拖动。缩放使用原版投影推导视野尺寸；部署仍通过原版投影与当前矩阵换算。浏览器验证了相机操作不改变逻辑步、原版校验值和命令数。外部部署成功后通过原版 UI 设置入口 `852c00` 隐藏部署提示，补上绕过触摸界面后的提示生命周期。

`native_fast_observer.py` 的只读 CModule 将旧读取器的相同字段复制到私有缓冲区，再组装原 schema；没有实现游戏规则，也不跳过逻辑、动画更新或状态帧。389 建筑场景静态读取 30 次从 296 ms 降为 25 ms；完整 6332 步输出与原慢读取路径逐字段相等。实际浏览器帧率另测，不能把读取器加速倍数当作显示帧率。

完整 HUD `8956c0` 的失败已定位到 `139a010` 对空 Supercell ID 对象的 `+0x20` 访问，尚未接入生产更新。当前仍不能声称完整官方界面或逐像素一致。

本轮证据：`../android-runtime/th11-production-full-state-verification.json`、`th11-fidelity-audit.json`、`th11-mechanism-coverage.json`、`th11-provenance.json`。


## 无损逐步数据与异步画面

`packed_battle_observations.py` 解码逐步二进制传输，保持历史观测的全部字段及顺序；`original_battle_client.py` 提供 AI 的按游标补取接口。完整数据档案的读锁独立于原版引擎/渲染锁，慢消费者不会因此阻塞画面，也不会静默漏掉步骤。详细接口和 episode 边界见 [AI_OBSERVATIONS.md](AI_OBSERVATIONS.md)。网页控制栏只读取所需的摘要；全量 AI 观测继续单独保留。

编码器只持有像素副本，可合并待编码画面；不会合并或丢弃观测。`image_step` 明确标记图像采集步数。暂停、手动操作及原版结束时等待当前画面，正常播放允许编码与模拟并行。

部署编码器使用 `.venv/bin/python native-engine-research/build_native_jpeg_transport.py`。它编译并推送 `libcoc_jpeg_transport_v4.so`，仅使用固定 Android 系统的 libjpeg，不修改 APK、原版 libg 或资源。新虚拟机或清空 guest 数据后应先恢复此文件。


原版 GPU 复制流水线见 `pipelined_original_readback.py`。它保留三个原版 staging buffer，借助原版复制命令自身的完成标志判断可读性，读取标志时使用与原版等待函数一致的互斥量。映射前仍调用原版 `131ff20`，不读取尚未完成的像素。`131ca60` 初始化围栏与 `131fd10` 复制提交均进入原版 context 的 `+0x3d0` 工作队列；初始化完成后，后续 GPU 复制完成等待覆盖此前提交的绘制工作。三槽上限限制在途画面，原版逻辑和逐步观测继续完整运行。暂缓绘制时累积 Stage 的 delta，下一次实际绘制使用累计时间，不省略每 tick 的原版视图、粒子或相机更新。

单纯合并绘制调用、仅复用缓冲区的实验均未展示明显收益，没有作为独立加速成果宣传；核心收益来自异步 GPU 复制、编码与逐步数据传输的流水化。实验性合并调用源码仅归档在 `diagnostics/`，不参与正式构建。


## SSH 观看与相机交互

默认画面为原版 1280×720 GPU 输出经 JPEG、VP8 编码后的 WebCodecs 视频，`/api/video` 与所有控制接口同在 8766；不需要额外转发端口。不支持 WebCodecs 时退回带相机元数据的 JPEG 流 `/api/frames`，也可手动选择。视频是有损传输，不是逐像素官方验收。编码只读取像素副本，不接触逐步 AI 档案。

相机手势先在浏览器 Canvas 上平移/缩放预览，结束后合并提交一次原版相机操作；原版重绘抵达后消除预览变换。鼠标滚轮围绕指针缩放，支持双指缩放、全图复位、全屏和拖动。图像元数据包含 `battle_id`、`step`、`camera_revision`；屏幕部署使用所见图像对应的原版投影，避免网络延迟下按更新后的相机换算。v4 原生编码器保留图像采集时的相机版本，而非发布时的版本。

当前覆盖审计可在 `/coverage.html` 查看。固定版本目录中的单位记录、原版成功部署、出生血量、特定机制效果和独立官方对照是不同证据，不能混称全部支持。


### 战场切换的相机版本修复

相机版本只在同一 `battle_id` 内比较。前端在创建战场和观察到外部战场切换时清空旧图像元数据、未绘制帧、局部变换及未完成的相机提交；旧 HTTP 成功/失败回调必须匹配提交对象，才可修改当前状态。否则上一场较大的版本号可能丢弃新场画面，并用旧版本请求相机而触发 `Camera changed`。

针对性浏览器验收：`.venv/bin/python native-engine-research/verify_camera_episode_reset.py`，报告 `../android-runtime/camera-episode-reset-verification.json`。战场切换在前端边界模拟，实际执行连续相机操作；包含 120 ms 网络延迟、额外 200 ms 响应延迟、4 类旧请求回调，战斗完整当前状态和命令数不变。本次没有修改原版引擎或服务端推进代码，也未重新进行整场回归；旧整场报告的前端散列保留为对应历史版本。


### 当前默认全图与连接恢复

前端默认固定全图；进入页面和创建对局后对齐一次原版全图相机。普通滚轮、Ctrl+滚轮和全图模式下的拖动不提交相机操作；用 ＋/− 按钮或对应键盘键主动进入细节模式后才可拖动，点“全图”重新固定。早期滚轮/双指缩放说明属于历史交互。

相机 POST 的网络失败或超时可能发生在操作已经执行之后，因此不自动重放；前端先按退避策略重读状态，再重建画面连接，收到匹配战场与相机版本的画面后解除同步等待。HTTP 业务错误仍单独报告。服务端正常并不能证明用户实际 SSH 转发链路全程正常。

验收脚本 `verify_camera_connection_recovery.py` 模拟未执行即断开、执行后响应丢失，并让状态读取短暂失败；全图/细节相机共四种情况均恢复且每次仅一个原始 POST。默认滚轮/拖动无相机请求、按钮细节拖动、创建界面默认全图（模拟创建响应以保留用户战场）均通过，原版战斗状态与命令未改变。报告：`../android-runtime/camera-connection-recovery-verification.json`。本轮未重新做整场性能验收，历史报告保留原版本散列。


## 当前常驻场景生命周期

`resident_original_scene.py` 在复用场景前排空原版 GPU 复制队列，调用原版整个 GameMode 析构/构造，并检查原版 GLES context 和 Stage 均保持同一实例。新战场重新构造 Home/Avatar/库存与原版关卡，命令观测器更新关卡引用并清空旧记录，逐步档案更换 episode ID。显式创建后旧游标拒绝，接口不再用 PID 表示 episode。没有热进程时执行原有冷启动；保留 `COC_FORCE_COLD_START=1` 作为研究对照。

原版资源缓存经 `0x109ca20` 查询，已完成的 SWF 经 `0x115cfc0` 复用；未加载的资源才走完整原版请求。首次使用新的资源集合仍可能较慢，不能将本轮 11 本数字外推为所有阵型/单位组合。长期重置内存上界尚未验收。

复测：`verify_resident_lifecycle.py` 独占一个自有研究组件，不重置公开 8766；`verify_live_resident_create.py` 则真实操作 8766 网页创建并留下初始 11 本场景。两个脚本的报告分别为 `resident-lifecycle-verification.json`、`resident-live-create-verification.json`。本轮生产整场与并行 AI 读取仍通过 6332 份全状态回归，见最新 `remote-frontend-verification.json`。

原版选兵/触摸链路目前仅完成进一步定位：GameMode 输入虚方法 `bf4550/bf4630/bf4730` 复制 0x58 字节事件后进入原版触摸分发；完整字段和原版选兵 UI 尚未接入。HUD 所需 SDK 原版对象 ctor `c5a6f0`、配置 `supercell_id_config.json`、delegate 初始化 `1398720`、原版 JNI 注册 `136de70` 已在独立组件试调用，delegate 初始化仍触发 ART 访问异常。探针 `probe_original_hud_owner.py` 不附加公开进程，失败报告不算功能支持。当前网页军队面板仍为自制控制器，部署执行仍使用原版命令。

## 原版 CombatHUD 部署界面更新

战斗子界面的原版创建/销毁/更新和原版输入链已恢复，原版部队栏、法术、英雄技能、援兵与攻城切换菜单现已实际运行。完整账号 SDK 根更新仍不调用；前述失败记录是该根入口的历史探针，不再表示 CombatHUD 本身不可用。默认选择“11本 · 原版部署、英雄与攻城援兵”，在底部原版卡片操作。实现、逐 tick 回归和浏览器证据见 [ORIGINAL_CONTROLS.md](ORIGINAL_CONTROLS.md)。

## 2026-11-14 英雄及启动页面修正

默认英雄本体已恢复，原版 shader 特性与专用材质工厂缺失的证据、修正地址及像素验收见 [英雄渲染记录](../docs/HERO_RENDERING.md)。暂停时仍刷新原版展示，不额外推进战斗。新增 1,200 帧真实原版渲染测量 RSS 约 493 MB 且无交换，完整战斗状态未变；见 `android-runtime/render-memory-current.json`。

HTTP 页面现在在引擎初始化前开始监听，显示真实启动阶段；初始化失败仍能显示错误和重试。Android 断连会使缓存 UI 状态失效。`start_reference_emulator.py` 默认使用 `--gpu host --display :9` 和 KVM；缺少 KVM 权限或显示服务时直接报错，避免静默退回极慢的软件 CPU 模拟。显式 `--gpu swiftshader` 仅留作对照。
