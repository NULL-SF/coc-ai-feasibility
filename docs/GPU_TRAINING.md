> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# 训练计算分工

更新：2026-11-20。网络结构、当前实验分别见 [共享网络](SHARED_TRAINING.md) 与 [训练计划](TRAINING_PLAN.md)。

- CPU：运行原版战斗模拟，当前两组各32个进程，支持运行时复用。
- GPU：模型前向和PPO反向更新。GPU1保留展示渲染；当前单档WAIT模型GPU3、九档WAIT模型GPU2。
- 8766展示：CPU原版逻辑、GPU渲染，遵循原版实时速度。
- GPU战斗引擎：已停止开发与测试，不是训练默认后端。当前实现未获得需要的吞吐优势，历史原因与跑分见 [探索记录](ATTACK_RESEARCH_HISTORY.md)。

模型设备默认auto，可显式`--device cuda:2`或`--device cpu`；当前实验配置显式采用`host-bionic`战斗后端。GPU空闲比例不能单独衡量训练效率，应同时看每分钟完成战斗、采样耗时、优化耗时、实际优化步数和验证收益。

当前batch128场、minibatch16局、每批3轮PPO。多数墙钟时间用于采样，单纯提高batch不保证吞吐提高，反复优化旧轨迹也不能代替新战斗。今后的性能修改仍以真实完整rollout吞吐和数值回归为依据。

本文件旧小课程跑分和旧运行命令已归档到`archive/research-cleanup-20261120/docs/GPU_TRAINING.md`。
