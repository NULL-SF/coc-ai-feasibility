# 原版战斗可视化性能验收（2026-11-13）

本地回环、SSH 限速模型和用户实际 SSH 链路是三个不同测量范围。文中的 45.74/54.50 FPS 是历史本地回环结果；当前远端观看改用 VP8 视频，最新结果以 `../android-runtime/remote-frontend-verification.json` 为准，不能将本地数字直接当作用户的观看帧率。全部 6332 步状态仍需逐字段回归。

目标与范围见 [REQUIREMENTS.md](REQUIREMENTS.md)。当前不是完整官方客户端，也没有全机制或官方逐像素一致性证明。

## 已实施

- Android 参考虚拟机启用 KVM 和第二张 RTX 4090 的 GLES 硬件渲染；原虚拟机的用户数据、固定原版库和资源保留。显示服务为 `:9`，指定 PCI `43:00.0`，没有切换正在进行计算的第一张显卡。
- 每批执行多个原版 tick，仍按每步 16 ms 调用原版逻辑、显示对象、粒子和相机更新，保存每一步状态。命令仍使用原版工厂、JSON 装载和执行队列。
- 原版 GPU RGBA 在 Android 中转换为 JPEG，浏览器不生成游戏画面。1280×720 输出保持完整；低分辨率裁切实验未进入正式服务。
- 服务端独立按时钟推进模拟，默认通过带逐帧元数据的 VP8 视频响应发送画面，JPEG 作为回退。浏览器状态查询、下兵、暂停独立于画面传输，不再逐帧请求推进。

## 实测与解释

同机 Chromium 回环测试：逐帧请求阶段约 9 帧/秒；首轮推流约 17.4 次画面变化/秒，仍有约 1 秒停顿。进一步修复原版 packed 粒子资源缓存和输入排队后，当前测得平均约 23.1 次画面变化/秒，P95 帧间隔 52 ms，最大约 66.8 ms。测量方法为 Canvas 在浏览器 animation frame 时采样 MJPEG 内容变化；旧逐帧方案按图像加载事件计数，两种方法不用于宣称精确百分比加速。

下兵卡顿已进一步定位为 `Deploy` 粒子资源按需解析，详见 [INPUT_RESPONSIVENESS.md](INPUT_RESPONSIVENESS.md)。当前基线的两次约 1 秒停顿已在正式服务复测中消失，不能外推为全部特效均不存在首次开销，也不宣称稳定 60 FPS。

上述数据不测量用户实际 SSH 网络。早期网页显示服务端瞬时出帧；当前新版网页已显示浏览器实际呈现帧率、接收带宽和模拟速度。MJPEG 带宽仍较大，慢连接会丢弃中间画面，而不是为旧画面积压队列；模拟继续由服务端推进。

## 验证证据

- `../android-runtime/visual-optimization-validation.json`：批量调用优化阶段的 6 类显式 step 回归，3928 帧全部等于原版无渲染组件参考；增加推流控制后的版本另以以下 881+517 帧集成测试验收。范围包含位置、兵种等级、狂暴、跳墙和非法部署；不是官方客户端基准。
- `../android-runtime/visual-performance-browser.json`：实际浏览器内容变化采样；暂停、单步、20 条原版部署返回值、完整 881 帧推流对局状态一致性。
- `../android-runtime/stream-controls-verification.json`：完整狂暴法术推流状态比对及播放中的部署/暂停测试；只以实际生成的通过报告为准。
- `../android-runtime/jpeg-transport-verification.json`：原始 GPU RGBA 与传输 JPEG 尺寸、朝向和误差检查；JPEG 压缩不是逐像素相同。
- `../android-runtime/hardware-gpu-surfaceflinger.txt`：当前 Android GLES 驱动报告。

复测从项目根目录执行：

```sh
.venv/bin/python native-engine-research/verify_visual_optimization.py
.venv/bin/python native-engine-research/benchmark_visual_browser.py
.venv/bin/python native-engine-research/verify_stream_controls.py
```

这些测试占用单场服务并重建对局，不应和用户操作同场执行。

## 当前环境恢复说明

图形服务使用 `android-runtime/gpu-probe/xorg.conf`（文件名沿用探针，但当前为正式独立显示配置）。虚拟机启动必须带 `DISPLAY=:9`、`-gpu host`、`-ports 5580,5581`，不应重新启动旧的 SwiftShader 命令。当前虚拟机进程保持 KVM 设备句柄；若设备 ACL 被回收，单独重启虚拟机会失败，需要在启动时恢复本地 KVM 权限。账号凭据不写入项目。

虚拟机重启后，运行 `restore_reference_guest.py` 恢复双栈出站隔离、Frida 回环服务和 ADB 转发，再启动 `coc-original-battle.service`。已有瞬态用户服务停止后可能被卸载，此时应按 `ORIGINAL_RENDERING.md` 的环境说明重新创建服务，而不是假定旧 unit 一定存在。


## 11 本大型场景的独立测量

上述约 23 FPS 属于早期小场景，不能代表大型战斗。本轮 11 本场景含 426 个初始对象，正常播放前移除临时机制审计钩子，本地 Chromium 前 25 秒测得 6.31 FPS，帧间隔中位数 150.9 ms、P95 202.3 ms、最大 284.9 ms；未测量 SSH 传输。仍明显低于官方客户端流畅度，不能称为性能目标已完成。

原生只读批量状态复制将 30 次状态读取由约 296 ms 降至约 25 ms；没有跳过逻辑步或完整状态。生产路径与独立慢读取路径的 6332 份完整状态逐字段一致。连续拖动画面不会下兵，相机操作不改变原版校验值；浏览器无脚本错误。

证据：`../android-runtime/th11-clean-browser-performance.json`、`../android-runtime/native-observer-benchmark.json`、`../android-runtime/th11-production-full-state-verification.json`。初始 426 个对象的数据 ID、位置、等级、弹药及防守英雄原生阵营读取见 `../android-runtime/th11-native-input-verification.json`。当前暂停在第 1560 步，可继续推进；截图为 `../android-runtime/th11-ready-browser.png`。


### 大场景卡顿的分段排查

在同一暂停 TH11 中继续推进 96 步，12 次 HTTP 调用共约 1846 ms。只读函数入口计时含探针开销：原版逻辑 29 ms、视图/粒子/相机更新约 97 ms、Stage 遍历 20 ms、GPU 读回等待 53 ms、JPEG 编码 236 ms。函数计时为 inclusive，不能将未归因差额直接全部算为序列化。多数时间尚在这些原版入口之外，原版逻辑和场景绘制不是本次主要耗时。

移除探针后的批量尺度复测：1/2/4/8/12 步的 HTTP 中位耗时分别为 69.30/79.49/102.12/148.38/193.15 ms，每个额外 tick 增加约 11 ms；每次 HTTP 响应约 116 KB。当前每 tick 完整状态经过 Frida JS 对象构建和跨进程序列化返回 Python，再在一次串行 advance 内绘制、读回和编码；浏览器只显示最新状态，但仍承担服务端全轨迹审计成本。下一步应分别测 JS 状态构建、Frida 传输与 Python 消费，并将审计存储、正常观看、画面编码调度分开，保留独立全量回归。不能简单用增加 GPU 数量解决。

证据：`../android-runtime/th11-live-phase-profile.json`、`../android-runtime/th11-batch-scaling-profile.json`。探针已卸载，战场继续保持暂停。


## 历史本地结果：无损数据与 GPU/编码流水线

此前本地验收使用完整 11 本综合战斗，同时运行真实 Chromium 和独立 AI 二进制消费者。实际画面内容变化平均 **45.74 FPS**，帧间隔中位数 **17.1 ms**、P95 **35.1 ms**、最大 **434.2 ms**；未测量远端 SSH。原来的 6.31 FPS 为优化前同类场景前 25 秒实测，最终数字覆盖整场，测量窗口不同，不宣称严格控制变量的精确加速倍数。仍不能宣称全程稳定 60 FPS，也没有隐藏最大间隔。

主要变更：

1. 每步原版完整快照以二进制跨 Frida 传输，原版校验/库存 getter 集中在只读 CModule 中调用；字段、原生调用参数和顺序保留。
2. 原版 GPU 复制使用三个 retained staging buffer，与 CPU 推进并行；只在原版完成标志就绪后调用原版等待、映射读取，绝不读取 GPU 未完成的缓冲区。
3. JPEG 在独立原生线程直接编码 GPU 像素副本，避免 JNI 数组/Bitmap 复制，保留 1280×720 和 quality 80。
4. 完整逐步档案、网页摘要和画面传输分开；档案读取使用独立锁，避免渲染锁饿死 AI 消费者。

6332 份生产完整状态、6332 份 AI 消费状态均逐字段等于历史原版慢读取轨迹；57 条命令成功，最终 62%。AI 故意停读 3 秒后仍补齐全部状态；取数耗时中位数 **5.36 ms**、P95 **7.52 ms**。这些数字是拉取请求加解码耗时，不包含 AI 模型推理，也不是每步数据的端到端年龄。

三缓冲和编码线程只允许旧的显示画面被替换；每个 16 ms 原版逻辑步、视图/粒子/相机更新及完整观测均保留。`image_step` 标记图像对应步数，静止操作和战斗结束会等待对应画面。所有逐步数据保留至显式创建下一场对局，AI 可凭游标补取；参见 [AI_OBSERVATIONS.md](AI_OBSERVATIONS.md)。

证据：`../android-runtime/th11-lossless-optimization-verification.json`、`../android-runtime/gpu-readback-pipeline-verification.json`、`../android-runtime/packed-baseline-regression.json`。正式代码散列包含在整场报告中。早期 26.50/29.12 FPS 两次中间阶段报告分别保存在 `th11-lossless-optimization-before-native-getters.json` 和 `th11-lossless-optimization-before-native-draw.json`，不代表最终状态。


### 最终交互与静止画面验收

实际点击坐标部署按钮，到原版命令成功并解码出画面的耗时为 **139.18 ms**；播放中 12 次相机操作中位数 **26.46 ms**、最大 **34.03 ms**。这段约 25 秒实际交互播放平均 **54.50 FPS**，帧间隔中位数 **16.7 ms**、P95 **33.1 ms**。1525 份完整状态逐步等于同一原版慢读取参考前缀，浏览器无脚本错误，拖动和手动首条部署没有改变预期物理轨迹。

页面最后暂停于第 1524 步，`image_step` 同为 1524；预设仍启用，可继续推进。JPEG 与当前原版 GPU RGBA 的朝向和尺寸校验通过，1280×720、quality 80，平均 RGB 误差 4.64（有损图像传输，不是逐像素官方客户端对照）。

证据：`../android-runtime/th11-optimized-interaction.json`、`../android-runtime/jpeg-transport-verification.json`、`../android-runtime/th11-ready-browser.png`。


## 当前 SSH 观看模型验收

用户通过 VSCode SSH 转发、本地浏览器观看。测试在 Chromium 网络层限制下载 5 Mbps、上传 2 Mbps、延迟 80 ms；AI 消费者位于服务器本机。此模型没有包含用户真实 SSH 线路、SSH 压缩/加密及本地设备解码差异，因此不等于用户实际网络验收。

默认改为 VP8/WebCodecs，目标 2.5 Mbps，限制关键帧峰值，保留 1280×720；JPEG 为显式回退。原始 JPEG 在大型场景每张约 190 KB，以约 50 FPS 发送会达到约 76 Mbps，SSH 中可能积压旧画面。视频只压缩显示像素，逐步 AI 二进制档案不受影响。

完整 11 本对局限速实测：画面内容变化平均 **35.59 FPS**，中位间隔 **16.9 ms**，P95 **66.5 ms**，最大 **500.2 ms**；接收带宽 **2.09 Mbps**。内容相同的连续呈现不计为变化，不能与浏览器呈现调用率混用，也不承诺稳定 60 FPS 或已经消除全部停顿。首轮 4 Mbps 方案平均 34.46 FPS、最长 764.5 ms、接收 3.48 Mbps，报告保留为 `remote-frontend-before-rate-limit.json`。

6332 份完整生产观测及 6332 份 AI 观测均与原版慢读取参考逐字段一致；57 条命令成功。AI 停读 3 秒仍补齐全部状态，读取加解码中位约 5.50 ms。这里是固定组件的跨读取路径回归，不是独立官方客户端对照。

滚轮在本地预览约 **23.2 ms**，缩放锚点误差约 **0.215 像素**；连续 36 次拖动只提交 1 次原版相机操作。拖动与双指手势不下兵；全图、全屏比例和 JPEG 回退通过。界面使用采集画面对应的相机版本换算屏幕部署坐标。

复测：

```sh
.venv/bin/python native-engine-research/verify_remote_frontend.py
.venv/bin/python native-engine-research/verify_remote_interaction.py
```

两项顺序执行，均独占并重建当前对局。证据：`../android-runtime/remote-frontend-verification.json`、`../android-runtime/remote-interaction-verification.json`。界面显示浏览器实际呈现率、接收带宽及模拟速度，可用于用户实际链路复核。


### 限速交互复测与当前战场

在同样 5 Mbps/80 ms 模型中，手动部署首个单位并播放约 19 秒，期间实际滚轮缩放和拖动：浏览器呈现调用率 **49.98 FPS**，P95 间隔 **34.5 ms**，最大 **149.9 ms**；下兵按钮点击到原版命令成功且新画面显示约 **184.5 ms**，四次滚轮本地预览为 **27.7–33.5 ms**。呈现调用包括内容相同的帧；这与整场的 35.59 FPS 内容变化计数、约 101 秒窗口不同，不能混称同一测量。

1191 份完整状态逐字段等于参考前缀，相机手势没有改变战斗轨迹。暂停下快速切换视频/JPEG、重复建立 JPEG 连接均通过，无浏览器错误。报告 `remote-interaction-verification.json` 中 publication age 从服务器发布 JPEG 时计算，不包含此前 GPU 读回及 JPEG 编码；不能当作完整动作延迟。

验收后战场暂停于第 1190 步，`image_step` 同为 1190；截图 `../android-runtime/th11-ready-browser.png`。可在 8766 点击“开始推进”继续预设进攻，或创建新对局。
