> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# 浏览器本地渲染的可行性

当前实现：服务器 Android 原版 `libg.so` 执行战斗和 Stage/GLES 绘制，读回 GPU 图像后编码传输；笔记本浏览器进行视频解码和 Canvas 合成。浏览器已经承担最后的显示，但尚未绘制原版场景几何与特效。

## 可选路径

| 路径 | 本地承担的工作 | 原版一致性与成本 |
| --- | --- | --- |
| 保留当前串流 | 视频解码、画面合成与输入采集 | 继续使用原版场景绘制；清晰度和延迟受源分辨率、编码与网络影响 |
| 笔记本运行原版 Android 可视化组件 | 原版场景、动画、特效和最终绘制 | 最有利于复用现有原版代码；需要本地安装匹配 Android 环境，不能称为纯浏览器渲染。与服务器之间还需初始场景、随机种子、逐步命令及校验同步 |
| 浏览器 WebGL/WebGPU 渲染器 | 网格、骨骼、精灵、界面、特效 | 技术上可开发；当前状态快照并未提供完整的原版视觉状态，必须继续提取动画、骨骼、材质、粒子、绘制顺序、遮罩与 UI 状态。仅有单位位置和血量不足以还原。属于新渲染适配，需要独立对照验证 |
| 原版 GLES 指令在浏览器回放 | 原版绘制命令的兼容执行 | 需要完整捕获 GPU 资源、状态、命令及其生命周期，并处理 GLES/WebGL 的 API 和扩展差异。尚未原型验证，不能声称直接兼容或更快 |

原版现有产物为 Android 原生共享库，不是 WebAssembly 模块；浏览器不能直接载入执行。通常的 C/C++ → WebAssembly 路径需要可编译源代码，而当前没有原版源码。二进制翻译或在浏览器模拟整个 Android 环境是其他研究路线，不能当作已解决方案。

在“优先复用原版、避免视觉偏差”的要求下，先补原版结算及生命周期；不把原版渲染器替换为未经验证的网页重绘。若以后优先消除远程画面压缩，先评估笔记本本地原版可视化组件。

依据：本项目 `native_scene_session.py`、`render_original_scene.py`、`live_video_transport.py`、`frontend/original.js`；[MDN：编译现有 C 模块为 WebAssembly](https://developer.mozilla.org/en-US/docs/WebAssembly/Guides/Existing_C_to_Wasm)、[MDN：加载与运行 WebAssembly](https://developer.mozilla.org/en-US/docs/WebAssembly/Guides/Loading_and_running)。本表后两条为工程可行性分析，尚无本项目性能或一致性证明。


### 2026-11-20 展示恢复记录

机器重启后原:9 Xorg与Android VM均不在，8766旧进程保留断开状态。当前使用已有:0 Xorg的NVIDIA-G1 PRIME provider恢复硬件渲染，启动环境：DISPLAY=:0，XAUTHORITY=/run/user/1000/gdm/Xauthority，__NV_PRIME_RENDER_OFFLOAD=1，__NV_PRIME_RENDER_OFFLOAD_PROVIDER=NVIDIA-G1，__GLX_VENDOR_LIBRARY_NAME=nvidia；执行start_reference_emulator.py --gpu host --display :0后执行restore_reference_guest.py，再载入回放。模拟计算仍为原版CPU。不能仅凭--gpu host认定硬件加速，应检查/api/compute或实际draw线程glGetString为NVIDIA，而不是llvmpipe。
