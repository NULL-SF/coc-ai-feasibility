> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# 常驻战斗可视化适配与验收

2026-11-22，固定国际服 APK 18.647.5，1～18 本常驻战斗内容。服务入口为 8766，实际使用 Android 原版战斗逻辑与 NVIDIA GLES 画面。部署版本 `permanent-visualization-20261122`；`/api/compute.loaded_sources` 记录进程启动时加载的关键源码摘要，可与磁盘内容核对。

本轮补齐召回回放的 `group_index` 保留、宠物与次级单位资源依赖、法术及能力召唤物资源依赖、手动宠物绑定及等级、英雄地空模式、常驻超级部队标识与数量提示、防守超级援军目录。更新了配置页此前过时的“超级部队及援军法术未开放”说明。

13 本来源预设只含其他阵型槽位的英雄字段，配置读取现保留这些字段，不再强行索取缺失的主槽位。切换场景时遇到原版 GameMode 释放阻塞，20 秒后退役该展示端拥有的 Android 进程，并重新载入请求场景；使用全新的原版会话，不改写战斗结果。正常释放仍复用原会话。超时释放、正常释放、原生错误保留均有回归检查。

| 实际 8766 展示用例 | 数量 | 结果 |
|---|---:|---|
| 自备部队与攻城器械，含常驻超级兵及器械释放 | 58 | 通过 |
| 常驻法术 | 18 | 通过 |
| 英雄与地空模式 | 7 | 通过 |
| 常驻宠物 | 12 | 通过 |
| 装备与原版技能激活 | 43 | 通过 |
| 受赠部队、法术与攻城器械 | 76 | 通过 |
| 回放载入、召回与原组再部署 | 1 | 通过 |
| 1～18 本防守预设 | 18 | 通过 |
| 18 本常驻守护者 | 3 | 通过 |

215 项进攻展示用例逐项创建场景，经真实展示端执行原生命令，核对提交与执行条数、返回码、场景错误以及渲染 JPEG。宠物另存截图。21 项防守展示用例逐项加载并推进。这里验证的是展示端接入与实际执行；召回、复活等具体效果生命周期的专项证据仍见既有原版核验报告。

配置页浏览器检查覆盖 4 位英雄的宠物与实际等级提交、英雄模式、17 种常驻超级兵目录；30 项相关回归通过。最后通过浏览器载入并播放 17 本验证集三星，检查真实视频帧增长和原生时钟推进。最终摘要与源码部署核对记录见运行目录。

证据目录：`runs/permanent-visualization-20261122/`。主要文件：`report.json`、`defense-report.json`、`regressions.log`、`resource-closure.json`、`browser.json`、`playback-browser.json`、`deployed.json`、`summary.json`。

可重跑入口：`tools/verify_permanent_visualization.py`；它占用 8766 的当前战场进行逐场检查。单元检查：`PYTHONPATH=.:tests .venv/bin/python -m unittest test_permanent_visualization test_permanent_offense test_configuration_input_audit test_attack_configuration_input -q`。
