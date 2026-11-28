> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

> 2026-11-16：默认模型已改为50×50格子＋逐实体编码，支持逐步配兵、全图落点和八类战斗操作。架构、实际接口与验证范围见 [SPATIAL_POLICY.md](SPATIAL_POLICY.md)。下文旧的64维输入与固定落点描述属于历史小课程。

# 引擎与训练接口 v1

原版布阵是独立 UI 会话：`/api/editor/create`、`state`、`touch`、`camera`、`export`。编辑触摸现在必须先 POST `/api/editor/input/bind`（battle_id），取得 input_token 后随每批 touch 提交。新页面绑定会通过原版取消函数释放旧指针；`/api/editor/input/reset` 仅接受匹配的 token/battle_id，页面退出可 revoke。它不属于进攻模型训练 worker，也不会改变正在运行的战斗。导出同时包含原版村庄、原版头像及投影后的战斗场景；原版头像中经过编辑器改变且已有 schema 的英雄模式/状态等字段才合并回防守输入。未审阅的皮肤/宠物数据发生改变时拒绝导出。详见 [ORIGINAL_LAYOUT_EDITOR.md](ORIGINAL_LAYOUT_EDITOR.md)。

## 初始化与生命周期

`HeadlessBattle.reset(scenario) -> observation`：结构校验后，用原版 home/avatar 加载器和完整 direct-attack 入口构造初态，返回新的随机 `episode_id`。默认 `backend='auto'` 使用 CPU 原版战斗推演：提供宿主服务时选择 `host-bionic`，否则选择 `android`。训练采用 CPU 多进程推演，GPU 负责模型推理和梯度更新。GPU战斗引擎已退休，显式`backend='gpu'`会给出错误提示。

GPU战斗实现已从活跃源码移除，封存在`archive/source-cleanup-20261120/retired-source.tar.gz`；显式`backend='gpu'`会报退休提示。GPU模型训练／推理与GPU渲染不受影响。历史数值和性能报告保留原路径，结论见[探索记录](ATTACK_RESEARCH_HISTORY.md)。

CPU 路径默认每次 reset 冷启动；训练可显式设置 `HeadlessBattle(reuse_runtime=True, max_resident_episodes=32)`，用完整原版 LogicGameMode 析构与构造复用逻辑进程和观测器，并按局数回收。小课程实际完成 132 局，见 [训练实跑](TRAINING_SMOKE.md)。没有可控原版 RNG seed。8766 展示服务默认使用 CPU 推演；已停止的 GPU 一致性验收记录保存在 `runs/gpu-engine-implementation-20261117/implementation-next-stage.json`。

scenario 延续现有 JSON：`layout.buildings/traps/heroFlags`、`army/spells/heroes`、`attacker/defender`。部队/法术/英雄 `level` 从 1 开始；建筑/陷阱 `lvl` 和 avatar 捐兵 `lvl` 从 0 开始。攻击方包括援军、器械和英雄装备的原版 avatar 数组，具体受 `extended_scenario.py` 已审阅字段约束。结构合法不等于官方本级容量、英雄阵容或装备规则合法；当前大混合测试场景可能超出实战配额。

初始配队是 episode 级输入，不能在战斗中由策略任意改库存。军队校验与编译先检查明确提供的容量、解锁范围和互斥规则，冻结后再进入进攻策略；两种兵的小课程策略已实际训练，通用多机制网络按训练方案扩展。阵型、配队、技能配置和版本共同计算 `scenario_sha256`。

已实现战前输入与军队编译：`build_draft_context(scenario, attack_options)`
只返回可见目标和本局进攻可选条件；`compile_army_plan` 校验并写入实际等级。
`reset(scenario, attack_options=..., army_plan=...)` 可直接加载已选军队，
`env.draft_context()` 保留原始可选范围。HTTP、CLI、未知援兵和显式候选采样
见 [DRAFT_PIPELINE.md](DRAFT_PIPELINE.md)。已有战斗观测仍是调试真值。

## 当前能读取的状态

| 字段 | 含义/边界 |
|---|---|
| `schema_version`, `engine_version`, `episode_id`, `tick_ms` | 外层协议，固定 tick 16 ms |
| `state.step`, `clock`, `native_checksum`, `ended`, `destruction` | 原版读取值；clock/destruction 的语义和单位按现有字段保留，不擅自当秒/百分比缩放 |
| `state.entities[].id/kind/village/data/name` | 活动对象数组；`village` 是 manager 槽位，**不是已验证的敌我 team 标签**；英雄进攻/防守对象可能都在同一槽 |
| `x_raw/y_raw` | 原版位置整数，动作坐标换算 512；训练额外生成归一化特征，原始值保留 |
| `hp_raw/max_hp_raw/hp_component_active` | 匹配已知 HP component 后才存在；缺失不能填成死亡 |
| `inventory[].data/count/level` | 原版商品 getter；英雄 count **不等于**未部署数量或技能是否就绪 |
| `action_candidates` | 由配置/库存生成的结构候选，附 `legality=unknown_native_validation_required`，**不是精确合法动作集合** |
| `capabilities` | 显式列出尚未恢复的状态能力，调用方必须检查 |

上述表格描述历史逐 tick 观测 ABI。额外的 `policy_state()` 提供已恢复对象的 `team/level`、技能就绪和使用状态、揭示事件、己方援兵及原版 50×50 部署 mask；CPU 使用它时需启用 `policy_observer=True`。`battle_outcome()` 单独返回原版星数、摧毁率、结束标记和剩余时间，CPU 默认入口也可调用。GPU 开发检查点另行保存完整 VM 内存、寄存器、随机和事件历史，恢复时校验版本与镜像。

仍未提供统一的公开接口：任意原版 RNG seed、完整路径/状态机、全部英雄模式和装备效果状态。内部对照观测器读取的攻击目标和冷却等字段用于数值核对，不自动成为玩家可见输入。

完整实体真值含隐藏陷阱和防守援军等特权信息。默认 envelope 标记当前能力，dataset 标记 `omniscient-debug`。训练通过 `coc_battle/spatial.py` 的可见性处理，隐藏未揭示陷阱和隐藏建筑，并使用公开侦察上下文；不能直接将完整实体真值输入策略网络。

## 动作和时序

`advance(steps=1, actions=[], episode_id=None)`：暂停式在线计算；`steps` 为 1–240。动作 `offset=k` 在本批第 k 个 tick **之前**按提交顺序入队，然后原版执行该 tick，保存 tick 后快照。offset 从 0 开始，必须 `<steps`；一次最多 100 个动作；世界坐标每格512原生整数单位；主世界范围[0,50)，接口接受[-64,128]内有限坐标交由原版判定，避免宿主伪造合法性。结构验证提前拒绝错误类型，战斗是否合法由原版验证。命令返回码非零或机制未发生必须入日志；不能把“提交成功”记成“部署成功”。

2026-11-22核验补充：原版命令入口另有随时间恢复的共享速率预算，会在实际执行前丢弃超预算命令；这些命令不会进入当前返回码日志，也不会自动延后执行。当前训练direct入口下，开局同tick提交8条仅执行1条，空推进60tick后同tick8条均执行并出生。`actions`列表长度、`commands`返回条数和库存消耗必须分别核对，不能用“返回结果均为0”代替执行完整性检查。证据见 `runs/same-tick-commands-20261122/report.json`，复验脚本 `tools/verify_same_tick_commands.py`。

同日根因核验：上述“开局”是本接口reset后的原版clock0，不代表经过原版准备阶段后的正常首次部署。direct及clan_war入口的初始计时器均为210秒，首次下兵切到180秒；先在准备阶段正常推进8tick再同tick部署8个，两个入口均全部成功，首次下兵后仍有180秒。原版构造函数确实将预算时间状态初始化为0；当前接入没有准备阶段推进。新运行应明确准备阶段初始化契约，不直接将clock0冷启动数量不足当作玩家开局规则。证据见 `runs/same-tick-commands-20261122/initial-budget-report.json`。该核验尚未改变此接口或旧运行的reset行为。

| kind | 参数 | 原版命令 |
|---|---|---:|
| `troop` | data, x, y | 7885 |
| `spell` | data, x, y | 7739 |
| `hero` | data, x, y | 7641 |
| `ability` | 英雄 data | 7060 |
| `siege` | data, x, y, source=army/donated, slot | 7885 |
| `reinforcement` | data=16000000, x, y | 7853 |
| `unload` | 器械 data | 7183 |

等待不是原版战斗命令：调用 `advance(n,[])`。所有命令使用共享原版 factory/loader/queue。`slot` 是原版器械槽位，不是捐兵数组索引；候选默认值未证明适用于全部配置，必须显示 `slot_verified=False`。

返回 `frames` 包含每一个 tick，`packed_frames` 为同批无损原始二进制，`commands` 包含实际观测到的返回码。`terminated` 仅来自原版 `ended`；`truncated` 在此接口恒为 false，由 rollout 外层根据时间/预算/故障管理。结束后不再允许推进；不会默认把“部队全部下完”当终局。

当前没有幂等 action_id 重试协议；同一 advance 重试会再次提交。策略 worker 应本地串行调用，故障时废弃 rollout，避免在超时后盲目重试。公开 envelope 不含指针，但 `packed_frames` 内的数据指针用于名称字典关联；它不是稳定的模型特征或跨进程对象 ID。

## 数据落盘

`EpisodeWriter(directory, env)` 写入初始 tick；每个 advance 返回后立即 `append(batch, decisions=...)`，再推断下一步。记录全部 tick，稀疏 policy 决策另记 actions sidecar。`finish(terminated=..., truncated=..., reason=...)` 检查最终 tick 已落盘；未写完则拒绝 complete。

manifest 使用临时文件原子替换，按 chunk 记录帧范围和 raw SHA256；没有 complete 的目录视为中断轨迹，不当成正常失败终局。当前不保证断电级 fsync，不支持中途恢复 native 状态。磁盘写失败必须停止 rollout；不能为了训练吞吐默默丢观测。


## 战争模式

场景顶层 `battle_mode` 可为 `clan_war` 或 `direct`；缺省 `direct` 保持历史回归。当前网页默认 `th11-original-controls` 普通进攻，主页面不再提供战争切换或战争预设。战争代码仅保留历史研究兼容，不作为训练主线。两种运行方式都由 `original_battle_mode.py` 选择原版入口，`mode_info` 返回回读的原版 LogicLevel mode（战争 5，普通回归 1）。不支持的模式在输入边界拒绝。

战争离线初始化执行原版 7080 攻击数据就绪命令，应用本地配置并恢复原版部署状态；其执行在 tick 0 前，记录在 `mode_info.offline_attack_data_command`。这项初始化没有伪造联网服务器，不能用于证明服务端握手或账号合法性。详见 `WAR_SCENARIO_DIRECTION.md`。


## 满攻满防配置

`POST /api/configuration/edit` 支持 `operation.op=full_configuration`，本数范围 1—18。返回固定等级、完整存量的场景和配队选项；标记策略在原版布阵导出及重载时保留并复核。详见 [FULL_CONFIGURATION.md](FULL_CONFIGURATION.md)。

`GET /api/configuration/native` 调用整段原版村庄/双方头像序列化函数，返回当前载入的配置、battle_id 和 step，供核对实际原版输入。18 本守护者以 `layout.guardian_manager` 和大本营 `m_currentGuardians_0` 保存；建筑超级等级为 `minilvl`，传统武器等级为 `wp_lvl`。

### 网页场景交接与会话身份

战斗和编辑会话状态增加只读 `townhall` 元数据。该值取载入场景的大本营等级，不改变原版对象或推进逻辑。

浏览器主页面的本数选择会传给配兵页 `configuration.html?townhall=N`；点击布阵入口会实际创建该本数编辑会话，再跳转 `editor.html?session=ID`。配置页载入布阵也带新会话 ID，避免复用旧编辑器。

`GET /api/editor/export?battle_id=ID` 在原版导出前检查会话身份；`POST /api/editor/camera` 可携 `battle_id`，在锁内检查身份。错配返回 JSON 400，不操作当前编辑器。参数对旧研究工具保持可选，浏览器路径始终绑定身份。配置已保存布阵的入口为 `configuration.html?source=editor&session=ID`，身份不符或尚未原版提交时明确拒绝。

### 独立进攻/防守档位（2026-11-15）

配置操作：`{"op":"full_configuration","attacker_townhall":11,"defender_townhall":6}`。范围均来自固定版本的全部 1—18 本；省略某一方时保留该方。兼容 `townhall` 作为防守本数别名。状态和约束报告均增加 `attacker_townhall`；原有 `townhall` 继续指地图/防守本数。原版头像仍使用各自从零开始的 town_hall_lvl 字段。

主页面和配置页均独立选择两方；链接同时使用 `townhall=D&attacker_townhall=A`。布阵具象化防守档位，进攻配队档位随同保存与自动同步，不能因进入/退出布阵被重置成防守本数。`editor/sync` 仅同步原版已提交结果，保留源战场版本检查；未改变的取消/关闭不重建战斗。


## 统一策略的命令与时间接口（2026-11-22）

`HeadlessBattle.execute_commands(actions)` 调用完整原版命令管理器0xe066e0，执行当前tick命令并返回真实观察，不推进clock。正常`advance()`随后处理空队列并执行全部原版tick。统一策略在每条命令后读取真实库存、单位、技能、召回组和剩余指令预算，避免预生成混合指令列表时漏掉前序操作的即时影响。

`UnifiedBattle`进入原版会话后正常推进8tick准备时间，再交给策略。此后最小等待为1tick，数量头可选择1..2048tick；8tick准备初始化不再意味着每次操作必须推进8tick。部署、法术、技能和再部署都共享实际原版预算，执行器核对提交数、执行数和结果。模型没有主动结束动作。

召回组由原版0xf14bf0读出，以原版7654命令整组重新部署。其成员保留原版对象、血量与状态，不重新增加普通兵或英雄库存。原版传送效果可能在后续tick继续产生召回组，观察层每次重新读取。技能就绪使用原版释放前的完整只读条件；镜像英雄通过原版实例标记区分，统一输入不把它们当作另一套宠物或装备的拥有者。

这些接口用于`training.unified_run`的新协议；现有`spatial_advance`和旧训练循环仍保留原本步进设置。实现、覆盖范围及验证报告见[统一策略方案](UNIFIED_ATTACK_POLICY_PLAN.md)。

统一策略v2使用 `HeadlessBattle.advance(1, commands, endpoint_only=True)`，一次生成一个完整action，全部同类同位置命令统一offset0入队；正常原版tick结束后才获取下一观察。`execute_commands`保留为底层原版探测API，v2 actor不调用它。wait(X)不提交命令，推进Xtick。
