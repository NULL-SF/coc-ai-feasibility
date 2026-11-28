# 部落冲突离线战斗与攻击模型

2026-11-29已收口交付：**完整修正V2**。本轮架构试错已停止，不再自动训练。

唯一最终交付目录是 [`releases/corrected-v2-20261129/`](releases/corrected-v2-20261129/README.md)，`releases/current`为其别名。本仓库的根目录Python包链接到冻结交付源码；原本机研究工作区不在此仓库内。

## 阅读入口

- [模型架构](docs/MODEL_ARCHITECTURE.md)
- [训练与验证流程](docs/TRAINING_WORKFLOW.md)
- [数据集来源与构建](docs/DATASET_BUILD.md)
- [模拟器构建](docs/SIMULATOR_BUILD.md)

公开仓库：[NULL-SF/coc-ai-feasibility](https://github.com/NULL-SF/coc-ai-feasibility)。模型和模拟器下载：[交付 Release](https://github.com/NULL-SF/coc-ai-feasibility/releases/tag/corrected-v2-20261129)。

先按 [新机器恢复与运行](docs/QUICKSTART.md) 安装依赖和恢复附件。单独克隆源码不包含模型与原生运行资源。

- [最终交付与使用方法](docs/DELIVERY.md)
- [一路以来的改动及最终去留](docs/CHANGELOG.md)
- [实验曲线与结果](docs/EXPERIMENT_RESULTS.md)
- [24组事实修正](docs/FACTUAL_CORRECTIONS.md)
- [目录划分](docs/DIRECTORY_MAP.md)
- [GitHub上传准备](docs/GITHUB_PREPARATION.md)

交付采用递归实体编码、3层全局融合、2层解码、原版条件输出头，FP32、tick1。选中检查点在固定64阵型验证中61个三星（95.31%）；同次训练末段九次验证均值85.94%。没有得到稳定超过修正V2的版本，也未达到100%三星。

```bash
.venv/bin/python releases/current/policy.py --device cpu
```

原版引擎固定国际服18.647.5、资源18.647.3；APK/原生资源及本地依赖不随源码上传。历史实验和数据在本机runs/保留，旧文档原稿在docs/history/。

此目录已是清理后的GitHub仓库。初始化依赖见 `docs/GITHUB_PREPARATION.md`；权重按 `MODEL_WEIGHTS.md` 单独发布。原工作区的 runs/、APK、缓存和原始聊天不在Git提交中。

独立恢复的实际通过范围与剩余条件见 [恢复检查记录](docs/CLEAN_RESTORE_VERIFICATION.md)。

完整原始数据和固定训练划分在datasets/，可编译的宿主源码在simulator/src/；原版引擎/权重仍按附件恢复。
