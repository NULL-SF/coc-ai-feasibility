# 交付训练与验证流程

最终入口为 `releases/current/train.py`，实现为固定runtime中的 `training/unified_run.py`、`unified_process_rollout.py`、`unified_rollout.py`、`unified_learner.py`。网络见 [模型架构](MODEL_ARCHITECTURE.md)，训练数据见 [数据构建](DATASET_BUILD.md)。本文不是历史V3实验启动计划。

## 一批训练的实际执行

```mermaid
flowchart LR
    A[固定catalog / 训练split] --> B[按大本营覆盖选择阵型]
    B --> C[每阵型8局 同一组比较]
    C --> D[模型自主选配军队/法术/英雄/装备/援军]
    D --> E[原版无渲染战斗至终局]
    E --> F[星数与摧毁率奖励]
    F --> G[组内标准化优势]
    G --> H[4轮 PPO 裁剪目标与熵更新]
    H --> I[保存检查点 / 同步采样模型]
    I --> A
    I --> J[每32批固定64阵型验证]
```

父进程拥有GPU推理模型和学习器；默认32个持久采样进程各自串行拥有原生运行时。配兵阶段只做模型决策，选中 start_attack 后才创建或重置该进程的CPU/Bionic引擎。不同worker的原生PID独立，不能把原生指针跨进程共享。

每批4组×8局=32局，同组使用相同阵型；模型选择军队、法术、英雄、装备、模式、援军与战斗动作。进攻账号选项在运行时由 `permanent_attack_profile` 构建，按同本数原版限制提供永久可用选项；防守阵型不为追求成绩偷偷改级或挪位。采样与回放复用类型化数字表示和不可变定义缓存；仅缓存输入，不缓存需要跨参数更新复用的旧计算图。

## 目标函数与数值检查

终局奖励 `R = 2 × stars + destruction/100`，不使用时间奖励。每组用终局奖励的均值/总体标准差得到优势；零方差组记录为诊断。没有价值头、critic、独立ref模型或随机初始化的参考策略。

PPO比例是当前策略相对本批采样策略的 `exp(logp_current-logp_sampled)`，裁剪范围由 clip=.2 控制。熵系数 .003。回放权重先按episode等权，再在该episode激活的配兵/战斗阶段间等权，最后在阶段内按决策数分摊，避免决策长的阶段自动获得更大权重。

首次回放检查采样概率和同参数重算的一致性，FP32最大log误差阈值1e-3；这不是“相对随机ref模型的KL”。更新后的KL是相对本批行为策略的漂移诊断。发生数值异常时保存失败批和状态，不默默修改采样概率。OOM会整分片清梯度并减少实际microbatch后重算，不能保留失败的部分梯度。

## 固定交付配置

| 参数 | 值 |
|---|---|
| 架构 / 精度 | 完整修正V2 / FP32，TF32关闭 |
| 随机种子 | 17 |
| 采样进程 / 推理批上限 | 32 / 32 |
| 训练组数 / 每组局数 | 4 / 8 |
| PPO轮数 | 每批4轮 |
| 逻辑回放窗口 / 每卡microbatch | 256 / 32 |
| 学习率 / backbone学习率 | 6e-5 / 2e-5 |
| 熵 / target KL早停 | .003 / 无 |
| 预算 | 1024批，累计4096次优化 |
| 验证间隔 / 验证阵型 | 32批 / 固定64张 |

原实验学习卡为0、1、3、4，推理卡为0。交付包装层接受 `--devices`，可配置当前机器设备并使用当前Python解释器；相对于CUDA_VISIBLE_DEVICES编号。单卡入口可运行，但不把双卡小验收当作所有显存规模的性能保证。

## 新训练、恢复与监控

先按 [QUICKSTART](QUICKSTART.md) 安装依赖、恢复模型/模拟器附件、设置资源链接。

```bash
.venv/bin/python tools/build_delivery_dataset.py --output runs/data-check
.venv/bin/python releases/current/train.py --output runs/my-run --devices cuda:0 --print-command
```

确认命令后去掉 `--print-command` 才开始训练。不传 --resume 就随机初始化；传 `--resume releases/current/checkpoints/training-final.pt` 恢复模型、优化器、累计步数和随机状态。预算是累计上限，最终检查点已完成4096步；继续训练应给更大的上限，例如 --optimizer-steps 8192。恢复时seed、数据清单、引擎等会校验，不能暗中更换基线。原检查点不被覆盖，新输出放独立目录。

另开终端运行 `tools/monitor_unified.py`，再用静态HTTP服务提供visualization目录。train.py写入新训练指针，监控读取manifest、状态、metrics和evaluation文件；默认没有新训练时显示冻结交付基线。命令见QUICKSTART。

## 产物与模型选择

run中保存 manifest.json、status.json、metrics.jsonl、每批episode摘要、evaluation-N.json、initial.pt/latest.pt/best.pt 和结束summary。实际检查点包含网络manifest、模型/优化器和随机状态，不是只有网络代码。

验证按固定数据及已记录seed执行，优先比较三星数，再比较总星数与摧毁率。选用batch960在64张验证上61张三星（95.3125%）；训练末段768–1024九次验证三星率均值85.9375%。它们分别是选中快照成绩和曲线窗口均值，不是独立测试集结果。数据中已知的同族跨split例外见DATASET_BUILD.md。历史对比看完整曲线及验证结果，不仅看单点。

## 已做的运行验收

独立环境实际完成两进程原版采样、双GPU四次PPO更新、临时检查点保存与精确重载；交付权重未改动。验收是运行完整性检查，不是新架构试错。报告见 `docs/evidence/gpu-restore-verification.json`，脚本为 `tools/verify_delivery_gpu.py`。
