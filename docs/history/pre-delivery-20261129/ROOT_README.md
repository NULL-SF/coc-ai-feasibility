# 部落冲突离线战斗与攻击模型研究

固定国际服18.647.5（资源18.647.3），在隔离Android/Bionic运行时执行原版`libg.so`，训练根据阵型自主进攻的模型。

## 当前入口

- [8766战场](http://localhost:8766/)：原版CPU推演、GPU渲染。
- [当前训练监控](http://localhost:8766/unified-training.html)：现有统一三头网络、official-actions-v3协议，2048次优化更新预算；5秒刷新。尚未切换下述网络v3。
- [旧架构监控](http://localhost:8766/entity-set-g8-training.html)、[历史WAIT对照](http://localhost:8766/attack-model-research.html)。
- [探索全过程](docs/ATTACK_RESEARCH_HISTORY.md)：问题、实验、结果与决策。
- [当前训练计划](docs/TRAINING_PLAN.md)：控制条件、评估和下一步。
- [当前状态](docs/CURRENT_STATUS.md)、[监控口径与曲线说明](docs/TRAINING_MONITOR.md)、[清理记录](docs/PROJECT_CLEANUP.md)。

远程访问转发8766，或将localhost换成可访问的机器地址。当前训练使用CPU多进程模拟、GPU训练／推理；GPU模拟器路线已停止，源码和相关工具／测试已归档，不在活跃目录。原始防守等级保留，接口遵循实际输入等级；当前训练选择合法满攻账号，并包含城堡受赠资源。

## 新训练的统一策略入口

新架构使用一个128维实体骨干、公共解码器和选择／数量／位置三个输出头，选配与战斗共用actor。战斗每次决策只生成一个完整action，同类同位置可选数量；入队后执行一个正常原版tick再刷新观察与mask，wait选择1..2048tick；不提供主动结束进攻动作。reward保持不变。

入口为`.venv/bin/python -m training.unified_run --help`；架构、动作协议、运行命令和验证范围见[统一策略实施文档](docs/UNIFIED_ATTACK_POLICY_PLAN.md)。最新行为核查、效率迁移和单/四卡实测见[实现复核](docs/UNIFIED_ATTACK_POLICY_AUDIT.md)。这是从零训练的新协议，不迁移旧checkpoint。旧实验及其监控仍按原有入口运行。

2026-11-23新增独立的[网络v3设计与完整讨论审计](docs/NETWORK_V3_20261123.md)：四套独立参数的集合前端、50×50空间优先融合、实体旁路、D=128、50×50粗位置加512偏移。使用`--architecture v3`显式选择，当前默认仍为`legacy`；新旧检查点和位置概率不混用。已完成原版执行、IPC训练闭环及305项全仓库回归，本轮未启动正式v3训练。v2效率路径的逐项适配及实测见[训练效率迁移](docs/V3_EFFICIENCY_20261123.md)。原版法术/镜像计时、技能效果、陷阱生命周期及攻击目标的补充读取见[运行时观测](docs/RUNTIME_OBSERVATION_20261123.md)。

## 代码与专题文档

| 入口 | 职责 |
|---|---|
| `coc_battle/` | 无渲染战斗API、军队编译、观测和动作 |
| `training/` | 空间／实体共享模型、配兵、rollout与PPO |
| `frontend/` | 浏览器战场与编辑器 |
| `native-engine-research/` | 原版绑定、规则查询、展示适配与核验 |
| `datasets/` | 原始阵型与来源 |
| `runs/` | 配置、指标、轨迹、检查点和研究证据 |
| `archive/` | 退休入口、旧文档与清理清单 |

- [共享骨干](docs/SHARED_TRAINING.md)、[空间策略](docs/SPATIAL_POLICY.md)、[计算分工](docs/GPU_TRAINING.md)
- [结构化输入](docs/STRUCTURED_INPUT.md)、[战前配兵](docs/DRAFT_PIPELINE.md)、[引擎API](docs/ENGINE_API.md)
- [实际等级与配置](docs/FULL_CONFIGURATION.md)、[原版布阵](docs/ORIGINAL_LAYOUT_EDITOR.md)
- [前端回归](docs/FRONTEND_QA.md)、[原版轨迹核验](docs/FIDELITY_AUDIT.md)、[端口转发](docs/FORWARDING.md)

专题文档中的历史课程和旧参数见其日期；当前配置以训练计划及实验config为准。

## 本地验证

从项目根目录使用`.venv/bin/python`，`PYTHONPATH=.`。当前WAIT相关回归：

```bash
PYTHONPATH=. .venv/bin/python -m unittest \
  tests.test_wait_actions tests.test_spatial tests.test_shared_training \
  tests.test_numeric_replay tests.test_recurrent_replay
```

原版运行需已有APK／资源和对应宿主依赖。核验报告按版本、负载与范围解释；原始数据、资源、必要检查点和数值核验报告保留。
