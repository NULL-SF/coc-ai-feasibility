# 数据集来源、构建与固定训练划分

原始数据已纳入普通Git文件，不再只有下载说明。入口为 `datasets/README.md`；以下统计和校验对应最终修正V2，不沿用旧文档中的50张或638张全可训练口径。

## 四层数据

| 层次 | 路径 | 内容 |
|---|---|---|
| 原始快照 | datasets/base-layouts/raw/ | 8,063文件、432,669,049字节，含原始JSON、CSV、来源元数据及补充阵型，原文保留 |
| 来源及筛选 | datasets/base-layouts/download-manifest.json、source-files.json、curated/ | 固定上游tree、文件SHA256、筛选与排除依据 |
| 固定实验集 | datasets/benchmark/corrected-v2-catalog.json | 431张候选、367训练、64验证；与releases/current/catalog.json字节相同 |
| 构建配方及差异 | datasets/benchmark/recipe.json、rebuild-differences.json | 每张阵型ID、family、split，排除条目、历史手动改动及导入表示变化 |

原始快照包含3427个JSON和4625个CSV等文件；它们不全是本次训练阵型。原始ZIP source-main.zip是解压内容的重复备份，不放普通Git，另保存为 dataset-source-original.zip 交付附件。所有解压内容及源文件哈希已入Git。

主要来源为下载清单记录的 Enjoyop2/Clash-of-Clans-data-assets，固定tree `26587c9757d9535ce568b651de28e1196ff90b94`，原ZIP SHA256 `cfcf17d752a3a80a2b6cdd62a4a6ba8bfbda63e84035d81fb63d87bd5237f20e`。补充来源及URL记录在raw/supplementary/的索引中。仓库保存来源信息，不将第三方数据冒充自建原创。

## 来源选择与输入投影

`native-engine-research/layout_library.py` 从 ALL_LEVELS.json 的 `v18.200.9` 版本引用解析阵型并去重，得到638张来源。这里的数据来源版本不是引擎版本；原版引擎固定18.647.5，配套逻辑资源18.647.3。

`training/layout_selection.py` 根据来源用途排除NPC、教程、哥布林关卡、脚本挑战、周年活动、英雄控制开发测试及未分类特殊场景；普通TH阵型即使在test目录也可保留。`curated/ordinary-home-layouts-v1.json`记录451张来源候选、187张用途排除；再结合原版输入兼容性，最终431张可进入训练清单，207张排除。原始文件不删除、不为了通过检查而改级或移动。

`layout_library.import_layout`、`extended_scenario.validate_scenario` 构建场景：保留防守建筑、墙、陷阱、等级、模式、位置及支持的附加属性；未知/不支持输入明确报错。不是使用历史 `materialize_full_defense_layouts.py` 默认将所有防守拉满。显式满防生成器保留为历史/单独预设工具，不是最终数据入口。

原版旧44格坐标会迁移为exp_ver=2并平移+3；保存该版本可避免再次迁移。守护者数组别名投影为原生 `m_currentGuardians_*` 槽位字段。当前重建中6张场景与历史快照的字面JSON不同，差异均为该守护者表示转换；经过相同原生输入投影后431张全部一致。逐字段差异见rebuild-differences.json。

## family和划分

family由建筑与陷阱的类型/坐标集合构造placement_key并SHA256，与来源文件名无关。通用 `training.layout_tasks.build_catalog` 会生成自己的三份划分，不能直接拿它替换训练过的固定清单。

最终实验清单沿用历史普通阵型筛选，再做按TH覆盖的85/15 whole-family分配，并保留之后明确的手动调整。**实际是367张train、64张validation，没有独立test。** recipe保存每张的固定归属，而不是新机器重新抽签。

有一项已记录例外：阵型 `f2ec2439ab79e090ffc5ced2` 被手动移到训练集，其同族 `bf8663b67c6331417b9d6c91` 留在验证集；它们是唯一的跨split family。保留原实验，不重写成“完全无同族交叉”。这64张成绩用于开发验证，不按独立盲测集表述。

实际没有验证样本的TH是1、2、3、5、6、7、8；历史sparse_townhalls字段有滞后，最终覆盖表按eligible中的实际split重新统计。不要将低本训练覆盖解释为所有本数均有验证覆盖。

## 可执行构建

先恢复模拟器资源并执行 setup_delivery_links.py（导入需要固定资源表），在仓库根目录运行：

```bash
.venv/bin/python tools/build_delivery_dataset.py --output runs/dataset-check
.venv/bin/python tools/build_delivery_dataset.py --output runs/dataset-rebuild --rebuild
```

第一条逐文件校验8,063个原始文件及638张引用的SHA，验证固定划分和声明例外，产出字节一致的catalog.json。第二条额外从raw重新导入、筛选和计算family，检查431张ID/family以及原生输入等价性。重建中间结果保存在raw-rebuild/，最终catalog仍用固定快照，避免元数据写法或通用划分规则改变既有实验。

工具不训练、不改原始数据、不覆盖旧目录。输出必须是新目录；verification.json包含文件数、哈希、覆盖、例外和重建结果。已实际执行通过，见 `docs/evidence/dataset-build-verification.json`。

## 训练时读取

train.py读取固定catalog，训练只从train中选择阵型，同组共享场景；账号可选项在运行时由permanent_attack_profile按原版规则构造。验证从固定validation中取64张，训练不把验证episode用于优化。奖励、模型选择与曲线解释见 [训练流程](TRAINING_WORKFLOW.md)。
