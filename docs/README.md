# 当前交付文档

- **CoC玩家：[一键安装与体验](PLAYER_GUIDE.md)**，自动安装、菜单启动、操作和排错。
- **AI开发者：[完整网络技术规格](NETWORK_SPEC.md)**，逐层架构、张量、输入与概率/训练数学合同。
- [实际模型层与状态张量清单](evidence/model-layer-inventory.json)；可用 tools/inspect_delivery_model.py 重新导出。

**新用户先看 [从零开始教程](GETTING_STARTED.md)**：项目是什么、下载什么、逐步命令、成功标志、训练和常见问题。原生画面与鼠标操作另见 [Android 首次启动](ANDROID_FIRST_RUN.md)。无需附件即可运行 `python3 tools/preview_project.py` 查看项目展示。

- [完整架构](MODEL_ARCHITECTURE.md)
- [完整训练与验证流程](TRAINING_WORKFLOW.md)
- [数据集来源与构建](DATASET_BUILD.md)
- [模拟器来源与构建](SIMULATOR_BUILD.md)
- [安装运行](QUICKSTART.md)
- [交付与附件](DELIVERY.md)
- [运行验收与截图](CLEAN_RESTORE_VERIFICATION.md)
- [事实修正](FACTUAL_CORRECTIONS.md)
- [改动去留](CHANGELOG.md)、[实验结果](EXPERIMENT_RESULTS.md)、[试错台账](EXPERIMENT_LEDGER.csv)

以上为当前交付入口。其余技术文档保留实现细节及历史方案；实验过程按日期查阅。历史原稿集中在history/，不作为新训练默认配置。
