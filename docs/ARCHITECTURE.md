# 当前交付架构入口

最终交付是完整修正V2。以下四份为当前规范：

1. [模型架构](MODEL_ARCHITECTURE.md)：输入、递归属性编码、三层融合、两层解码、条件输出头和合法性。
2. [训练流程](TRAINING_WORKFLOW.md)：账号与配兵、采样进程、GRPO/PPO、权重、验证、恢复与监控。
3. [数据集构建](DATASET_BUILD.md)：完整原始数据、来源、筛选、family/split、转换及固定清单。
4. [模拟器构建](SIMULATOR_BUILD.md)：原版库与资源、Bionic/ART、宿主源码编译、装配及验收。

新机器运行见 [QUICKSTART](QUICKSTART.md)，最终验收记录见 [恢复验收](CLEAN_RESTORE_VERIFICATION.md)。历史架构原稿保存在history/pre-delivery-20261129/ARCHITECTURE.md。
