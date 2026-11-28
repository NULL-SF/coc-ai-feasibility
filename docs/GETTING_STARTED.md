# 从零开始使用 Clash Offline Lab

这份教程解释手动安装的每个环节。**只想尽快上手的CoC玩家，优先使用 [一键安装与体验](PLAYER_GUIDE.md)**；AI开发者可以接着看 [完整网络技术规格](NETWORK_SPEC.md)。不需要先读历史聊天或实验记录。

## 这个项目究竟做什么

这是一个研究“AI 怎样打部落冲突”的离线实验项目。

给定一个防守阵型和可用的进攻资源，模型先选择部队、法术、英雄等配置，再决定在哪里部署、何时开技能、等待多久。战斗由保存的原版游戏引擎计算，训练程序根据最终星数和摧毁率更新模型。

你可以把它分成三部分：

| 部分 | 通俗解释 | 在哪里 |
|---|---|---|
| AI 模型 | 已训练好的“决策者”，输出配兵与战斗动作 | Release 的 model-weights.tar.gz |
| 战斗模拟器 | 执行动作并计算战斗结果的原版引擎运行环境 | Release 的 simulator-runtime.tar.gz |
| Python 程序与数据 | 把模型、模拟器、训练和展示连接起来 | 当前 GitHub 仓库 |

本项目在本机保存的引擎与场景中运行，不需要登录你的正式游戏账号。它不是安装到手机后自动接管在线游戏的插件。

当前交付的是**完整修正 V2**：经过事实与协议修正的最终基线。它已经训练好，可以直接加载；从头训练是另一个可选步骤。

## 先选你要做到哪一步

| 你的目标 | 需要下载什么 | 是否需要 GPU | 读到哪里 |
|---|---|---|---|
| 看懂项目、浏览截图与曲线 | 克隆 GitHub 仓库 | 不需要 | 第一部分 |
| 让已训练模型在本机完成安装检查 | 仓库 + 模型包 + 训练模拟器包 | 不需要 | 第二部分 |
| 训练自己的模型 | 上述内容 | NVIDIA GPU | 第三部分 |
| 在浏览器操作真实战斗、布阵 | 上述内容 + Android 五个分卷 | 不要求训练 GPU，但需 KVM | [Android 界面教程](ANDROID_FIRST_RUN.md) |

**首次建议：先完成第一部分，再完成第二部分。** 不用一开始下载全部约 10 GB 附件，也不用编译模拟器。

“训练模拟器”与“Android 整机”是两条运行路径：前者在 Linux 上直接运行原版引擎，主要用于模型训练和检查；后者启动完整 Android 虚拟机，主要用于原生画面和鼠标交互。

## 开始前：在哪里输入命令

下面的命令输入到电脑的**终端**，不是浏览器地址栏，也不是 Python 的 `>>>` 提示符。代码块中的每一行依次执行；行末 `\` 表示命令在下一行继续。

除明确说明外，所有命令都在**仓库根目录**执行，也就是能看到 `README.md`、`tools/`、`datasets/` 的文件夹。Linux 上可以执行 `pwd` 查看当前位置、`ls` 查看文件。新开终端后需要重新 `cd` 进入这里。

第一部分只用 Python 与浏览器。第二部分起，已验收环境是 **Ubuntu 22.04、x86_64、Python 3.11**。Windows/macOS 可以浏览展示，但本项目的原生引擎不能直接在其上运行；Apple Silicon/ARM 也不是这里的已验收运行平台。GPU 只在第三部分训练时需要。

## 第一部分：不安装模型，先看项目

### 1. 获取源码

Linux/macOS 在终端、Windows 在已安装 Git 的终端中执行：

```bash
git clone https://github.com/NULL-SF/coc-ai-feasibility.git
cd coc-ai-feasibility
```

如果提示找不到 `git`，先安装 Git。Ubuntu 上可以执行：

```bash
sudo apt-get update
sudo apt-get install -y git python3
```

Git 会下载源码、数据和截图，不会下载 Release 中的模型与模拟器大文件。仓库包含约 413 MiB 的原始数据，克隆会比普通代码示例更大一些。

### 2. 启动展示

```bash
python3 tools/preview_project.py
```

Windows 如果没有 `python3` 命令，可用 `py -3 tools/preview_project.py`。终端应显示：

```text
项目展示：http://127.0.0.1:8080/showcase/
```

浏览器打开该地址。你应该看到：项目介绍、战斗与布阵截图切换、模型架构、验证曲线和三个使用入口。

这一步展示的是保存的截图与实验结果，**不会启动模型或真实战斗**。看完后回到终端按 `Ctrl+C` 关闭展示服务。关闭后网址不再可用，再次运行同一命令即可。

若程序运行在远程服务器，`127.0.0.1` 指的是服务器本身。在你自己的电脑另开终端执行 `ssh -L 8080:127.0.0.1:8080 user@host`，把 user 和 host 换成服务器用户名与地址，然后用自己电脑的浏览器打开上面的 URL。

## 第二部分：在 Linux 上跑通已训练模型

这一部分是命令行操作，没有游戏画面。你会依次完成：准备 Python → 下载附件 → 解压 → 检查环境 → 加载模型 → 执行小场景检查。

建议预留至少 **20 GB 空闲磁盘**供仓库、压缩包、解压资源和 Python 依赖使用；这是便于操作的预留量，不是实测的最低要求。两个核心附件下载约 1.90 GB，训练模拟器解压资源约 3.62 GB；Python 依赖另占空间，即便只用 CPU，交付锁定的 PyTorch 包也可能较大。

### 1. 安装系统工具和 Python 环境

在 Ubuntu 终端、仓库根目录执行：

```bash
sudo apt-get update
sudo apt-get install -y curl ca-certificates bubblewrap util-linux tar gzip \
  libgl1 libegl1 libnss3 libx11-6 libxcb1 libxkbcommon0 acl
```

`sudo` 可能要求输入**你自己的 Linux 登录密码**，输入时终端不显示字符是正常的。

下面选一种 Python 安装方式即可。

**如果已经有 Python 3.11：**

```bash
python3.11 --version
python3.11 -m venv .venv
```

若 `venv` 不可用，安装该 Python 发行方式配套的 venv 包；也可以改用下一种方式。

**如果没有 Python 3.11：使用 uv 安装到当前用户目录。** uv 是 Python 环境管理工具；这里仅用来安装解释器，不改变模型或训练配置。

```bash
curl -LsSf https://astral.sh/uv/install.sh -o /tmp/coc-uv-install.sh
sh /tmp/coc-uv-install.sh
"$HOME/.local/bin/uv" python install 3.11
"$HOME/.local/bin/uv" venv --python 3.11 --seed .venv
```

采用 uv 的默认安装位置；若安装器打印了不同路径，用它显示的路径替换上述 uv 路径。命令依据 [uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/) 和 [Python 安装文档](https://docs.astral.sh/uv/guides/install-python/)。

两种方式最终都应得到仓库内的 `.venv/` 文件夹。接着执行：

```bash
.venv/bin/python --version
.venv/bin/python -m pip install -r requirements-training.txt
```

第一条应显示 `Python 3.11.x`。第二条下载模型与引擎需要的 Python 依赖，时间取决于网络；最后应无安装错误并返回终端提示符。这里统一使用 `.venv/bin/python`，无需另行激活虚拟环境。

依赖文件锁定了本次交付的 PyTorch 等版本。若下载失败，先确认网络与错误消息，不要直接删除版本号或换成任意最新版。

### 2. 下载两个运行附件和校验文件

打开 [交付 Release 页面](https://github.com/NULL-SF/coc-ai-feasibility/releases/tag/corrected-v2-20261129)，在 **Assets** 中下载：

| 文件 | 作用 | 大小约 |
|---|---|---:|
| model-weights.tar.gz | 已训练模型与可恢复的最终训练状态 | 53 MB |
| simulator-runtime.tar.gz | 训练实际使用的原版引擎与运行资源 | 1.85 GB |
| SHA256SUMS | 检查下载文件是否完整 | 1 KB |

把这三个文件放在仓库根目录，和 `README.md` 同一层。浏览器默认可能下载到“下载”文件夹，需要自行移动。

Linux 也可以直接下载，无需 GitHub 登录或 GitHub CLI：

```bash
curl -fL --retry 3 -o model-weights.tar.gz \
  https://github.com/NULL-SF/coc-ai-feasibility/releases/download/corrected-v2-20261129/model-weights.tar.gz
curl -fL --retry 3 -o simulator-runtime.tar.gz \
  https://github.com/NULL-SF/coc-ai-feasibility/releases/download/corrected-v2-20261129/simulator-runtime.tar.gz
curl -fL --retry 3 -o SHA256SUMS \
  https://github.com/NULL-SF/coc-ai-feasibility/releases/download/corrected-v2-20261129/SHA256SUMS
```

不要下载页面自动生成的 “Source code” ZIP 代替这些附件；源码本身不含模型参数和引擎资源。

### 3. 校验并解压

```bash
sha256sum --ignore-missing -c SHA256SUMS
```

应至少看到这两个文件各自显示 `OK`（中文系统可能显示“成功”）：

```text
simulator-runtime.tar.gz: OK
model-weights.tar.gz: OK
```

`--ignore-missing` 表示不检查你尚未下载的 Android 等可选附件。若出现 `FAILED`，不要继续解压，重新下载对应文件再校验。

校验通过后：

```bash
tar -xzf model-weights.tar.gz
tar -xzf simulator-runtime.tar.gz
.venv/bin/python tools/setup_delivery_links.py --assets-root simulator-assets
```

解压命令成功时通常没有输出。模型包恢复到 `releases/corrected-v2-20261129/checkpoints/`；引擎包恢复到 `simulator-assets/`。最后一条把程序所需的资源路径连接起来，输出中的 `missing_external_directories` 应为 `[]`。

这里的 `releases/current` 是指向最终交付目录的别名，不需要手动复制模型。

### 4. 确认环境和模型能加载

```bash
.venv/bin/python tools/check_delivery_environment.py
```

成功标志为最外层的 `"passed": true`。该工具会检查 Python、依赖、资源路径和 Linux 隔离权限。`optional_android_kvm` 在这一步为 false 不影响训练引擎；它只影响后面的 Android 整机界面。

接着：

```bash
.venv/bin/python releases/current/policy.py --device cpu
```

应输出含以下字段的 JSON（路径按你的机器变化）：

```json
{"parameters": 2444067, "device": "cpu", "loaded": true}
```

实际输出还包含 release 和 checkpoint 路径。`loaded: true` 说明交付模型已经在 CPU 上成功加载；这一步没有进行战斗。

### 5. 让模型与引擎一起运行

```bash
.venv/bin/python tools/verify_delivery_end_to_end.py
```

这个小检查会：让模型完成一次进攻选配，执行前四次战斗决策，让原版引擎继续推进到终局，然后检查动作概率能否重算、梯度是否正常，并在内存中做一次临时学习更新。

成功后会打印 `"passed": true`，并保存：

```text
runs/delivery-end-to-end.json
```

可以用 `cat runs/delivery-end-to-end.json` 查看完整报告。上次独立恢复检查约 26 秒；你的机器可能不同，不把该时间当作性能承诺。

**重要区别：这是一项安装与接口检查，只让模型做前四次战斗决策，不是“用完整 AI 策略评测一整局”。** 报告里即使为 0 星，也不能据此判断交付模型水平。它不会打开浏览器、覆盖权重或启动长期训练。

到这里，已训练模型和原版训练引擎都能在你的机器上协同运行了。要看画面与鼠标操作，继续 [Android 界面教程](ANDROID_FIRST_RUN.md)；要学习训练，继续下面第三部分。

## 第三部分：训练自己的模型

### 1. 先确认 GPU 可用

```bash
nvidia-smi
.venv/bin/python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())'
```

需要第一条能列出显卡，第二条输出 `True` 和至少 `1`。如果输出 False，先解决 NVIDIA 驱动与当前 PyTorch CUDA 构建的兼容性。CPU 安装检查通过，不代表 GPU 环境也已经准备好。

`cuda:0` 表示程序可见的第一张 NVIDIA GPU。如果设置了 `CUDA_VISIBLE_DEVICES`，编号相对于该变量筛选后的设备。

### 2. 从头训练

先只打印将要执行的命令：

```bash
.venv/bin/python releases/current/train.py --output runs/my-first-training \
  --devices cuda:0 --print-command
```

这一步不会训练。确认设备与输出目录后，去掉 `--print-command` 才真正启动：

```bash
.venv/bin/python releases/current/train.py --output runs/my-first-training \
  --devices cuda:0
```

默认使用 32 个采样进程；每个采样进程运行自己的原版引擎，GPU 负责模型计算。CPU/内存较紧张时可加 `--workers 2` 减少并行引擎数量；这不等于保证任意小显存都能训练。默认累计预算为 4096 次参数更新，训练不是几秒钟完成的演示。

**没有传 `--resume` 就是随机初始化、从头训练，不会自动使用下载的模型继续学习。** 从头训练仍需要模拟器资源；本教程先下载权重是为了先检查安装。

### 3. 或者，在交付训练状态上继续训练

不要同时执行本节和上一节；按你的目的选择一种，并使用不同的输出目录。

```bash
.venv/bin/python releases/current/train.py --output runs/continued-training \
  --devices cuda:0 \
  --resume releases/current/checkpoints/training-final.pt \
  --optimizer-steps 8192
```

`training-final.pt` 已经完成 4096 次更新。`--optimizer-steps` 是**累计上限**，8192 表示再训练至累计 8192 次；若仍用默认 4096，会立即判断预算已完成。交付的 `policy.pt` 是选中的推理模型快照，`training-final.pt` 是这次训练最终状态，两者不是同一个训练时刻。

### 4. 查看进度

训练终端保持运行。另开终端进入同一个仓库根目录，启动监控整理程序：

```bash
.venv/bin/python tools/monitor_unified.py
```

再开一个终端，同样进入仓库根目录，启动网页服务：

```bash
.venv/bin/python -m http.server 9000 --bind 127.0.0.1 --directory visualization
```

浏览器打开 http://127.0.0.1:9000/unified-training.html 。三个终端分别负责训练、整理监控数据、提供网页。没有启动新训练时，默认页面是交付基线的历史快照，不代表新训练正在进行。

检查你的输出目录（例如 `runs/my-first-training/`），会逐步产生配置 manifest、状态、训练指标、验证结果和检查点。模型每 32 批在固定 64 个阵型上验证一次，不是每一步都有新验证成绩。看曲线和窗口均值，不要只比较偶然一个高点。

关闭浏览器不会停止训练。要停止命令，回到对应终端按 Ctrl+C；检查点只对应已成功保存的时刻。更完整的训练参数、奖励和产物说明见 [训练流程](TRAINING_WORKFLOW.md)。

## 出问题时先看这里

| 现象 | 先检查什么 |
|---|---|
| `No such file or directory`，找不到 tools/ 或 .venv/ | 是否在仓库根目录；Python 环境是否已创建 |
| 找不到 `python3.11` | 按第二部分的 uv 方式安装解释器，再创建 .venv |
| `ModuleNotFoundError` 或找不到 torch | 是否用 `.venv/bin/python`，是否完成 requirements-training.txt 安装 |
| 下载是 HTML、压缩包打不开或 SHA256 FAILED | 用 Release 的实际 Assets 链接重新下载；不是网页地址或源码 ZIP |
| `missing_external_directories` 非空 | 模拟器包是否解压到当前根目录，是否存在 simulator-assets/ |
| `passed: false`，Linux namespace / bwrap 权限失败 | 当前主机/容器是否允许用户和网络命名空间；检查报告给出的具体错误，不能仅靠换模型解决 |
| 展示页打不开 | 对应服务终端是否仍运行，URL 端口是否正确；远程运行需要 SSH 转发 |
| 8080 端口已占用 | 改用 `python3 tools/preview_project.py --port 8081`，浏览器也改成 8081 |
| GPU 输出 False | 检查 NVIDIA 驱动、PyTorch CUDA 版本及可见设备 |
| 恢复训练后立刻显示 budget_complete | 累计更新上限必须大于检查点已完成步数 |
| 监控曲线没有变化 | 是否启动新训练与 monitor；是否正在查看历史快照 |

如果仍然无法运行，反馈：操作系统与架构、正在执行的完整命令、完整错误输出，以及 `check_delivery_environment.py` 的 JSON。不要只提供网页“打不开”或最后一行错误。

## 常见概念，不用先读模型论文

| 词 | 在本项目里的意思 |
|---|---|
| 模型 / 权重 / 检查点 | 决策网络 / 学到的参数 / 保存的模型及可能的训练状态 |
| 推理 | 使用现有参数做决策，不更新模型 |
| 训练 | 根据对战结果更新参数 |
| 选配 | 开战前选择军队、法术、英雄等资源 |
| 采样 | 让模型实际打一些对局，收集动作与结果 |
| 优化 / 更新 | 用采样结果学习，修改模型参数 |
| 验证集 | 固定的对照阵型，用于观察训练效果；本项目没有独立测试集 |
| tick | 引擎的时间单位；1 tick = 16 ms 模拟时间，wait 数量 N 表示等待 N tick |
| Release / Assets | GitHub 的版本发布页 / 该页附带的可下载文件 |
| KVM | Linux 提供的虚拟机加速能力，只在 Android 整机路径需要 |

只想使用项目，到这里即可。研究实现时，再看 [模型架构](MODEL_ARCHITECTURE.md)、[数据集构建](DATASET_BUILD.md)、[模拟器构建](SIMULATOR_BUILD.md)。历史 V3 方案不是当前默认运行配置。
