# 架构与拆分

## 已实现

```mermaid
flowchart LR
    Policy[策略 / rollout worker] --> Core[HeadlessBattle Python API]
    Core --> Commands[共享原版命令工厂与队列]
    Commands --> Logic[Android Bionic libg 逻辑 / NullContext]
    Logic --> Observer[每 16 ms 原生快照 / 二进制读取器]
    Observer --> Policy
    Observer --> Journal[EpisodeWriter 分块轨迹]
    Human[浏览器 frontend] --> Proxy[独立静态服务 / API 代理]
    Proxy --> Viewer[可视化运行适配器 8766]
    Viewer --> Commands
    Viewer --> Render[ART / 原版场景 / Stage / GLES]
    Render --> Video[异步画面传输]
    Video --> Human
```

`coc_battle` 不导入 HTTP 服务、ART bootstrap、渲染器或视频传输。无渲染模式使用既有原版 NullContext 工厂，推进原版 `102eb00`，提交相同的原版命令，复用相同原生快照和二进制解码器。Android 系统库可能因 `libg` 依赖加载 libEGL/libGLES；这不等于创建图形上下文。验收检查 Stage 不存在、无 ART 画面宿主与 emulation GPU 驱动。

共享代码从可视化服务拆出：`native_command_observer.py`、`native_command_queue.py`、`input_validation.py`。命令不依赖部署卡片、屏幕坐标或触摸。可视化交互仍保留原版 UI 调用，供人类操作和展示。

## 尚未完成的拆分

可视化适配器仍有自己的 episode 生命周期，**不是已经能随时附着到无渲染进程的 renderer**。原版视图监听器必须在创建场景前接入；不能向已有 NullContext 进程随意补建场景并宣称状态一致。

当前实用方式是：训练全程无渲染，保存 scenario 与逐步命令；抽样使用独立可视化进程复现相同输入，逐 tick 对照 checksum 与状态。需要 renderer 真正成为任意时刻可插拔的观测消费者，必须进一步恢复原版 snapshot/restore 与视图重建，当前没有这种保证。

`native-engine-research` 仍被公开 API 兼容层引用。没有一次性移动上百个固定版本文件，以免破坏工具脚本中的相对路径及证据来源。后续按依赖闭包迁移到 `coc_battle/native/v18_647_5`，每批移动后执行完整轨迹回归。

## 运行和并发

- 一个 `HeadlessBattle` 只在一个 worker 中串行使用；不共享 Frida session 或原生指针。
- 不同 worker 使用不同 Android native PID；当前仍共享一个 guest 的 CPU/RAM，不能按宿主 386 GB 内存假定可无限扩容。
- 当前 bridge 固定 emulator-5580 / Frida 27043，不伪装成已支持任意 serial；扩容前应将这些配置参数化，并做隔离与重置压力测试。
- reset 目前冷启动并等待 RNG 条件；保持诚实的吞吐统计，分别报告 reset、有效 tick/s、决策/s、完整 episode/s、RSS 峰值。不能用画面 FPS 代表训练速度。
- 训练不绑定真实时钟：一次 advance 1–240 个原版 tick。策略降低决策频率不等于跳过模拟或观测。
- Native OOM/桥接异常必须废弃或明确截断当前 rollout，不能静默重启后继续使用相同 episode ID。
