# 最终交付版本（2026-11-29）

唯一最终交付目录：[`../releases/corrected-v2-20261129/`](../releases/corrected-v2-20261129/README.md)。`releases/current` 是它的别名。

采用完整修正 V2：2444067 参数、递归实体属性编码、3 层全局融合、2 层解码、原版条件输出头。FP32，关闭 TF32；普通动作 1 tick，wait 数量 N 等待 N tick。逻辑回放窗口256，四卡物理微批量各32，推理批量32。

保留24组事实与协议修正，详见[事实修正表](FACTUAL_CORRECTIONS.md)。不纳入未证明收益的控制JSON增量、空间分支、分支内部Transformer、额外数值残差和字段学习加权。没有稳定超越修正V2的实测结果，不将研究目标记为达成；用户已要求停止试错。

| 交付项 | 路径 | 含义 |
|---|---|---|
| 固定源码 | `releases/corrected-v2-20261129/runtime/` | 最终模型及规则实现；根目录同名源码不作为交付来源 |
| 推理权重 | `releases/corrected-v2-20261129/checkpoints/policy.pt` | 原训练流程best.pt，第960批 |
| 训练终点 | `releases/corrected-v2-20261129/checkpoints/training-final.pt` | 第1024批，保留优化器与随机状态 |
| 模型加载入口 | `releases/corrected-v2-20261129/policy.py` | 默认加载交付权重 |
| 手动训练入口 | `releases/corrected-v2-20261129/train.py` | 不自动启动训练 |
| 校验及审计 | `releases/corrected-v2-20261129/release.json`、`evidence/` | 文件SHA256、规则修正及验证记录 |

固定64个验证阵型：选中检查点61/64三星，95.3125%，平均2.953125星、摧毁率99.21875%。同次训练末段768～1024批九次验证的平均三星率85.9375%。前者是选择后的验证成绩，后者是训练末段水平，不混用。尚未达到100%三星。

交付时已通过实际打包源码的严格权重加载、52个观测的动作合法性与CPU采样/回放一致性检查。没有为本次整理启动新训练。APK及原生资源属于外部运行依赖，GitHub源代码准备包不包含它们。

使用命令与接口见[交付README](../releases/corrected-v2-20261129/README.md)。
