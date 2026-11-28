# 原始阵型数据集

当前阵型库直接读取 `raw/enjoyop2-clash-of-clans-data-assets/repository/ALL_LEVELS.json` 中 `v18.200.9` 的版本引用。638 个去重条目的来源文件保持原文；建筑、城墙、陷阱数量及等级均不预先拉满。

导入投影保留防守对象的主等级、数量、位置、模式和原始升级字段，旧坐标只做声明的版本转换。账号生产队列、布局槽位不是本局军队，留在归档中。障碍物保留；固定资源缺少 decos.csv，非战斗装饰物留在原文件，预览明确提示未载入数量。未摆放的装饰物属于账号库存。

归档通常没有独立防守头像。优先读取上传场景的 defender 或原始 Hero Hall 等级；来源缺少驻守英雄等级时使用原版默认一级，并在预览提示。援军按实际等级和数量保留；城堡容量不足会明确报错。

原始挑战/测试阵可能超过普通玩家存量和英雄限制。这些差异作为来源提示，由原版加载器处理，不删除建筑、改级或移动。超出固定资源表、格式或坐标范围的输入明确拒绝，保留原文件。原始特殊字段由固定版本原版解析器解释，不能承诺跨版本所有附加字段都保持相同有效状态。

2026-11-16 全库输入检查：614/638 条可导入，另外 24 条原因逐项保存在 android-runtime/input-levels-audit/raw-catalog.json。这是输入与数据保留检查；原版实际运行另用代表性场景核对。

之前的满防副本已移入 archive/full-defense-dataset-20261116/，不再是数据入口。显式 full_configuration 仍可生成预设；默认 input_configuration / input-levels-v1 按输入加载。

核对命令（项目根目录）：

```bash
.venv/bin/python tools/verify_input_levels.py
.venv/bin/python tools/verify_input_levels_live.py
```

结构化输入与完整信息流见 docs/STRUCTURED_INPUT.md。


2026-11-20 普通主世界训练来源筛选：`curated/ordinary-home-layouts-v1.json`列出全部638张来源中的451张候选与187张排除记录。排除NPC/教程/哥布林关卡、脚本挑战/周年活动、英雄控制开发测试及尚未分类的特殊图。普通TH阵型即使位于test目录也保留。原始JSON未删除、改级或改位置；候选来源筛选不等于已完成所有玩家建筑数量/摆放合法性验证。规则见training/layout_selection.py，新建训练catalog默认应用，可显式include_special=True复现历史。

当前TH11旧清单50张筛后保留27张（18训练/5验证/4测试），沿用原family及split，排除23张。新清单：runs/attack-model-research-20261119-max/fixed-army-anchors/th11-ordinary-home-catalog-v1.json。八组native-architecture-study-20261120仍使用旧50张，不中途改训练或验证数据；其成绩应按混合来源历史实验解释。
