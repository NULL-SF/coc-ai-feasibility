> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# 原版小场景训练实跑

2026-11-16 已完成配队和战斗策略的真实训练闭环：生成进攻条件与公开目标 → 神经网络选择军队 → 原版引擎执行 → 读取结算 → PPO 更新 → 交替训练 → checkpoint 恢复和训练后评测。

本轮完成 132 场原版对局，配队策略与战斗策略各更新 5 次。所有对局自然终止，保留 348,624 帧观测与 2,284 次策略决策。联合平均摧毁率为训练前 50%、训练后 50%；固定训练后的战斗策略，初始配队为 12.5%，训练后配队为 50%。

## 1 运行范围

| 项目 | 本轮实现 |
|---|---|
| 环境 | 固定 18.647.5 原版逻辑，普通进攻，无渲染独立进程 |
| 场景 | 两座建筑的小课程，变化加农炮方位与实际进攻等级 |
| 进攻条件 | 3 本进攻条件、6 人口、一级或二级野蛮人与弓箭手 |
| 配队策略 | 独立神经网络，选择 7 种人数配比 |
| 战斗策略 | 独立 64 隐层 GRU，选择兵种顺序与四个边界下兵点 |
| 下兵时钟 | 可部署时每 8 ticks 一次；该课程中不学习延迟下兵 |
| 等待时钟 | 军队已全部部署、仅剩等待时推进 240 ticks，全部物理 tick 仍执行并保存 |
| 输入 | 公开目标建筑的分类聚合、可匹配的血量、我方实际等级与库存；64 维 |
| 奖励 | 已核对语义的原版摧毁率增量，范围按 0 至 1；gamma=1 |
| 更新 | recurrent PPO 与时间尺度一致的 GAE，独立优化器 |
| 运行设备 | CPU，战斗网络 33,930 参数 |

本轮场景单独生成，不改写原始阵型库。法术、英雄技能、自由坐标和动态敌军显露尚未进入这次训练；完整星数优先目标仍需接入稳定的原版星数读数。当前奖励版本为 native-destruction-percent-v1，没有自行推算星数。

配队阶段只使用 DraftContext。全部可见建筑都进入聚合，不因固定长度丢掉多余实体。原始 IDs 只做环境侧 HP 关联，不作为数值特征；隐藏守军、陷阱和隐藏建筑不进入配队特征。

## 2 实际命令

依赖与完整运行：

~~~bash
uv pip install --python .venv/bin/python -r requirements-training.txt

.venv/bin/python -m training.run \
  --config configs/training_smoke.json \
  --output runs/my-native-training
~~~

本次为验证恢复，在战斗策略更新两次后写 checkpoint，再继续余下阶段：

~~~bash
.venv/bin/python -m training.run \
  --config configs/training_smoke.json \
  --output runs/native-training-smoke-20261116 \
  --stop-after-updates 2

.venv/bin/python -m training.run \
  --config configs/training_smoke.json \
  --output runs/native-training-smoke-20261116 \
  --resume runs/native-training-smoke-20261116/latest.pt
~~~

检查入口：

~~~bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/audit_training_run.py runs/native-training-smoke-20261116
.venv/bin/python tools/verify_headless.py
~~~

checkpoint 保存两套网络、优化器、模型版本、课程进度、Python 和 PyTorch RNG 状态。seed 控制模型采样和课程选择，原版游戏 RNG 尚未提供可控 seed。

## 3 训练和反馈的核对结果

| 核对项 | 结果 |
|---|---:|
| 原版完整对局 | 132 |
| 原版模拟 ticks | 348,492 |
| 保留观测帧 | 348,624 |
| 模型决策 | 2,284 |
| 战斗 PPO 更新 | 5 |
| 配队 PPO 更新 | 5 |
| 指令拒绝 | 0 |
| 配队 actor 输出头参数变化范数 | 0.83248 |
| 战斗 actor 输出头参数变化范数 | 0.79368 |
| 摧毁结果分布 | 0% 共 14 场，50% 共 59 场，100% 共 59 场 |

审计读取了每场全部二进制 journal，检查帧连续性、原版终局、初始库存实际等级、逐步奖励之和、动作 mask 与行为模型版本。配队更新期间战斗网络逐参数保持不变；战斗更新期间配队网络同样保持不变。

更新代码会拒绝旧版本 PPO 样本，使用完整 episode 计算回报后再优化；本轮短课程直接重算整段 GRU，不将片段末尾当成终局。测试另覆盖原版终局与人为截断的 bootstrap 差异、等待长度对应的 GAE 时间尺度、数值有限性和奖励反馈能提高更好动作的概率。

两套 actor 输出头均发生实际变化，排除了只有价值网络更新而策略未更新的情况。保存后重新加载，推理 logits 与原模型一致。阶段索引和模型版本连续，checkpoint 恢复没有从头重训。

## 4 训练前后评测

四个固定评测上下文使用相同进攻等级与人口，其中两个改变炮塔方向和整体位置。每个条件各执行一次确定性策略；这里的均值用于小规模诊断。

| 上下文 | 初始配队与初始操作 | 训练后配队与训练后操作 | 初始配队与训练后操作 |
|---|---:|---:|---:|
| 0 | 50% | 100% | 0% |
| 1 | 100% | 50% | 0% |
| 2 | 0% | 50% | 50% |
| 3 | 50% | 0% | 0% |
| 平均 | 50% | 50% | 12.5% |

训练后配队从 2 个野蛮人加 4 个弓箭手，变为 4 个野蛮人加 2 个弓箭手。固定最终战斗策略比较时，新配队取得更高成绩，说明整局反馈确实改变了选配并影响战果。

联合结果尚未提高；旧配队与新控制器组合出现了退化。这提示后续训练应同时监测固定军队和联合军队成绩，扩大保留军队覆盖，并保留按验证表现选出的模型版本。四个小场景不足以判断整个方法优劣，也不需要把这次流程测试提升为全阵型强度验收。

![训练批次与固定评测结果](../runs/native-training-smoke-20261116/training-results.png)

## 5 发现并处理的工程问题

最明显的瓶颈是重置。冷启动约 26 秒，每次冷启动都要等待原版初始化条件。新增训练专用的有界逻辑进程复用：调用完整原版 LogicGameMode 析构 0x102db60 和构造 0x102da60，重新加载场景，同时保留已经初始化的数据与 Frida 观测器。

初次尝试仅保留逻辑进程、每局卸载观测器时，重置仍约 25 秒；保留观测器、重置其命令记录与 level 引用后，独立四轮验证的常驻重置约 0.15 至 0.18 秒，每轮 881 帧与冷启动完全相同。本轮训练中常驻重置中位数为 0.215 秒，冷启动中位数为 26.463 秒。

模型推理总计约 1.73 秒，原版推进约 38.68 秒。此结果对应小课程，不能直接换算成完整 11 本阵型吞吐。每 32 局重建一次原生进程，更新点 RSS 约 167 至 168 MiB。默认 HeadlessBattle 仍使用冷启动；训练显式设置 reuse_runtime=True。

## 6 文件与下一阶段

| 文件 | 用途 |
|---|---|
| training/run.py | 采样、训练阶段、交替更新、评测与恢复 |
| training/models.py | 配队 MLP、战斗 GRU 与 actor/value 头 |
| training/learner.py | PPO、完整回报和按 ticks 计算的 GAE |
| training/rollout.py | 原版完整对局、动作概率、回执和 journal |
| training/curriculum.py | 独立小课程与合法人数配比 |
| coc_battle/tensorizer.py | 公开字段与库存的 64 维编码 |
| coc_battle/rewards.py | 原版摧毁率与区间奖励 |
| configs/training_smoke.json | 本次可复现配置 |
| tools/audit_training_run.py | 完整训练审计 |

[训练结果](../runs/native-training-smoke-20261116/summary.json)、[完整审计](../runs/native-training-smoke-20261116/audit.json)、[逐阶段日志](../runs/native-training-smoke-20261116/metrics.jsonl)与[checkpoint](../runs/native-training-smoke-20261116/latest.pt)均保存在同一运行目录。

已验证的基础训练流可以继续扩大场景和可选动作。优先补充逐版本评测与 checkpoint 保留、合理军队覆盖，再开放施法与英雄控制、动态可见性和更完整阵型课程；这些扩展沿用现有实际等级、配队编译和轨迹协议。
