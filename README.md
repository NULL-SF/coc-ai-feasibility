# Clash Offline Lab · 部落冲突离线战斗 AI

这是一个在本地离线环境中训练 AI 打部落冲突的研究项目。给定防守阵型和可用资源，AI 先选择部队、法术与英雄，再决定部署、技能和等待；保存的原版游戏引擎执行动作并计算结果。

仓库提供已训练模型、训练程序、数据、原生引擎运行附件与界面。无需连接你的正式游戏账号。第一次接触本项目，请先读 **[从零开始教程](docs/GETTING_STARTED.md)**：它从终端与下载操作开始，逐步说明每一步的成功标志和常见错误。

**最终版本：完整修正 V2** · 244 万参数 · FP32 · 递归实体编码 + 3 层全局 Transformer + 条件动作解码。

[玩家一键安装](docs/PLAYER_GUIDE.md) · [AI开发者：完整网络规格](docs/NETWORK_SPEC.md) · [手动安装教程](docs/GETTING_STARTED.md) · [模型与模拟器下载](https://github.com/NULL-SF/coc-ai-feasibility/releases/tag/corrected-v2-20261129) · [模型架构](docs/MODEL_ARCHITECTURE.md) · [实验曲线](docs/EXPERIMENT_RESULTS.md)

![原生战斗界面](docs/figures/delivery-native-battle.png)

*真实恢复验收截图；界面回放列表含历史模型，截图不代表最终交付模型的战绩。*

## CoC 玩家：安装后直接体验

已验收目标为 **Ubuntu 22.04 / Intel或AMD 64位 / 可用KVM**。无需GPU，不用理解AI代码。打开终端复制：

```bash
curl -fsSL https://raw.githubusercontent.com/NULL-SF/coc-ai-feasibility/experience-v1/install.sh -o /tmp/coc-install.sh && bash /tmp/coc-install.sh
```

安装器自动准备Python、下载并校验模型与模拟器、恢复Android、启动原生界面；可能需要本机管理员密码。默认安装目录 `~/coc-offline-lab`，建议预留60GB磁盘，首次下载约10GB另加Python依赖。需要网络能访问GitHub。没有curl时先安装curl；没有KVM时用 `bash /tmp/coc-install.sh --mode model` 体验CPU模型。

以后只需：

```bash
cd ~/coc-offline-lab
bash play.sh
```

菜单包括原生手动战斗/布阵、AI完整小场景、静态展示和环境诊断。AI小场景是命令行对战，不与手动战场网页自动联动。**安装及体验都不启动长期训练、不覆盖交付权重。** [玩家完整图文指南 →](docs/PLAYER_GUIDE.md)

## AI 开发者：从真正的网络与建模开始

[完整网络技术规格](docs/NETWORK_SPEC.md)逐层解释：类型/字段/状态embedding、数值与向量编码、三分支归属门控、递归聚合、召回英雄完整路径、张量形状、全局与条件Transformer、数量/坐标分布、联合概率、组相对PPO目标和缓存/并行合同。

另附 [从实际检查点导出的层与张量清单](docs/evidence/model-layer-inventory.json)（187个状态张量）、[事实修正](docs/FACTUAL_CORRECTIONS.md)、[训练流程](docs/TRAINING_WORKFLOW.md)和[数据集构建](docs/DATASET_BUILD.md)。最终网络与历史V3方案有明确区分。

## 先看项目：只需 Python 3

```bash
git clone https://github.com/NULL-SF/coc-ai-feasibility.git
cd coc-ai-feasibility
python3 tools/preview_project.py
```

打开 **http://127.0.0.1:8080/showcase/**，查看界面截图、架构流程和验证曲线。无需安装依赖、下载模型或启动模拟器。此页面是静态展示；实时对战另按运行指南启动。

## 开始使用

| 你想做什么 | 从这里开始 | 需要什么 |
|---|---|---|
| 了解项目与查看展示 | 上面的展示命令 | Python 3 |
| 加载模型、跑通原生对战验收 | [从零开始 · 第二部分](docs/GETTING_STARTED.md#第二部分在-linux-上跑通已训练模型) | Python 3.11 依赖、模型包、训练模拟器包；Linux x86_64 |
| 从头或恢复训练 | [训练流程](docs/TRAINING_WORKFLOW.md) | 前述环境与 NVIDIA GPU |
| 操作原生战斗和布阵界面 | [Android 界面逐步教程](docs/ANDROID_FIRST_RUN.md) | Android 分卷、KVM 和界面服务 |

首次运行无需下载 Android 整机与 SDK/NDK。安装与附件恢复的完整步骤见 [运行指南](docs/QUICKSTART.md)。

## 模型如何决策

```mermaid
flowchart LR
    A[实体、资源与全局状态] --> B[递归对象编码 D=128]
    B --> C[3 层全局 Transformer]
    C --> D[2 层条件解码]
    D --> E[合法操作 → 数量 → 位置]
    E --> F[原版引擎执行]
    F --> A
```

一个策略同时负责选配与战斗。最终版本使用完整修正 V2 的条件自回归输出头，无独立空间网格分支；V3 等方案的去留见 [改动汇总](docs/CHANGELOG.md)。

## 已有结果

| 数据 / 模型 | 结果 |
|---|---:|
| 固定训练 / 验证阵型 | 367 / 64 |
| 末段 9 次验证平均三星率 | 85.94% |
| 选中检查点的验证三星数 | 61 / 64（95.31%） |

![验证曲线](docs/figures/architecture-validation.png)

选中检查点为 batch960，末段均值覆盖 768–1024 批。固定验证集参与方案选择，无独立测试集。尚未得到稳定超过修正 V2 的方案，也未达到 100% 三星。完整对照与第二种子复测见 [实验结果](docs/EXPERIMENT_RESULTS.md)。

## 目录与文档

唯一冻结交付目录为 [`releases/corrected-v2-20261129/`](releases/corrected-v2-20261129/README.md)，`releases/current` 为其别名。

| 目录 | 内容 |
|---|---|
| releases/current/ | 模型加载、训练入口与冻结源码 |
| datasets/ | 完整原始数据、筛选配方与固定训练/验证划分 |
| simulator/ | 模拟器宿主源码与构建清单 |
| showcase/ | 无依赖可视化展示 |
| docs/ | 使用、架构、实验与构建文档；历史材料在 history/ |

[数据集构建](docs/DATASET_BUILD.md) · [模拟器构建](docs/SIMULATOR_BUILD.md) · [24 组事实修正](docs/FACTUAL_CORRECTIONS.md) · [交付验收](docs/CLEAN_RESTORE_VERIFICATION.md) · [全部文档](docs/README.md)

模型检查点与原生资源通过 Release 附件恢复，不进入普通 Git。引擎固定国际服 18.647.5、资源 18.647.3。本项目为非官方研究项目。
