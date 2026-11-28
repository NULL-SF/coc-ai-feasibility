> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

> 2026-11-16：默认模型已改为48×48格子＋逐实体编码，支持逐步配兵、全图落点和八类战斗操作。架构、实际接口与验证范围见 [SPATIAL_POLICY.md](SPATIAL_POLICY.md)。下文旧的64维输入与固定落点描述属于历史小课程。

# 从原始阵型到 AI 结构化输入

固定引擎 18.647.5、资源 18.647.3。当前默认保留输入等级。
`coc_battle/structured_input.py` 已实现 `coc-policy-input-v1`，由无渲染接口
`HeadlessBattle.observe()['structured_input']` 与 `GET /api/structured-input`
共同使用。战前配队输入、进攻条件、ArmyPlan 校验编译和显式候选守军采样
已实现，见 [DRAFT_PIPELINE.md](DRAFT_PIPELINE.md)。配队与 GRU 战斗策略、
小课程 tensorizer 和 PPO learner 已完成实际训练，见
[TRAINING_SMOKE.md](TRAINING_SMOKE.md)。完整等级分布采样与多机制网络仍待扩展。

配队到训练的完整目标流程见 [TRAINING_PLAN.md](TRAINING_PLAN.md)。下文描述
当前 v1 的实际接口；目标协议新增战前账号条件和配队结果，二者不等同于
战斗中的剩余库存。首版主线为普通进攻 `direct`。

## 完整流程

```mermaid
flowchart TD
    P[原始目标 + 实际进攻条件] --> Q[配队输入与校验 小课程策略已运行]
    Q --> A[原始阵型 + 双方实际配队/等级]
    A --> B[冻结 Scenario：数量、位置、等级、来源]
    B --> C[结构与版本检查：不补齐、不拉满]
    C --> D[原版 home/avatar/inventory 加载器]
    D --> E[原版逐 tick 推进与只读观测]
    B --> F[结构化 adapter]
    E --> F
    F --> G[全局 + 静态地图 + 动态实体 + 库存 + 可用性]
    G --> H[小课程已实现 张量化 历史记忆 策略网络]
    H --> I[结构化部署/施法/技能/等待动作]
    I --> D
    E --> J[命令回执 + 每 tick journal]
    B --> J
    J --> K[小课程已实现 序列 batch 与模型更新]
```

未来等级采样发生在战前：先确定账号与目标的实际条件，再选择合法军队，
形成完整 Scenario。等级不是配队模型可自由提升的动作。模拟器加载后不
重新随机，策略不能在战斗中任意替换库存。当前还没有启用自动等级采样。

## 1. 本局场景事实

配队 `level` 为一基等级；布局 `lvl`、头像升级行 `cnt`、援军 `lvl`、装备
升级值为零基索引。这些字段各转换一次，模型看到的等级统一为一基。
原版建造中对象可有 `lvl=-1`，以 `under_construction=true` 单独标记。

以下是字段示意，省略了完整建筑、头像与英雄记录，不能直接当成完整对局：

```json
{
  "configuration_policy": "input-levels-v1",
  "battle_mode": "direct",
  "army": [{"data": 4000000, "count": 20, "level": 6}],
  "spells": [{"data": 26000000, "count": 2, "level": 5}],
  "heroes": [{"data": 28000000, "count": 1, "level": 35}],
  "attacker": {"town_hall_lvl": 10},
  "defender": {"town_hall_lvl": 10},
  "layout": {
    "exp_ver": 2,
    "buildings": [{"id": 500000001, "data": 1000008, "lvl": 10, "x": 20, "y": 20}],
    "traps": [], "heroFlags": []
  }
}
```

本数决定合法上限，实际等级由场景给定。防守城堡容量读取布局中的实际
城堡等级；进攻城堡单独配置。进攻人口、实验室等完整账号进度目前仍按
本数对应的已支持上限检查，没有模拟全部账号养成依赖。

页面保存和创建使用 `op: input_configuration`：同步城堡容量、英雄头像
与装备记录等派生信息，保留主等级与存量。显式 `op: full_configuration`
仍可生成满配预设。等级冲突、超容量、资源表没有的等级会明确报错。

## 2. 模型的结构化输入

| 组 | 字段 | 来源与处理 |
|---|---|---|
| `global` | step、elapsed_seconds、双方本数、模式、ended、native_clock、native_destruction | 原版与场景；星数/剩余时间暂为 null |
| `map.static_entities` | ID、类型、组别、等级、格坐标、占地、城墙、模式、弹药、武器/超级等级 | 场景初始配置；隐藏陷阱标 privileged |
| `entities` | ID、类型、kind、native_village、实时位置、HP、最大 HP、HP 比例、关联的初始等级 | 逐 tick 原版观测；ID 与类型同时匹配才关联配置 |
| `configured_inventory` | 类型、来源、初始数量、实际等级 | 自备部队/法术/英雄与援赠单位分开 |
| `inventory` | 原版库存等级、数量 | 英雄库存数量不等于出战/技能就绪 |
| `availability` | 各特征是否已恢复 | 缺失为 null，进入网络时配合特征 mask |

静态等级标记 `level_source: scenario_initial`，不伪装成原生实体等级读数。
当前尚未完整读取新生成单位的原生等级和 team，不能按类型猜：同类自备兵
与援军可能不同级，召唤物也可能另有等级。未关联实体的 level/team 保持
null，`availability.native_level=false`。

完整真实输出保存在：
`android-runtime/input-levels-audit/structured-input-example.json`。

## 3. 类别、空间和数值编码

- 类型 ID 通过版本绑定的类别字典进入 embedding，不按 ID 数值大小输入。
- 实体 ID 只用于时序关联，不当作有大小含义的连续特征。
- 原版位置保留整数 `position_raw`，每格 512；另存归一化
  `raw/(512*48)`。静态位置为占地左上角，动态位置来自原版，二者不混为
  同一坐标标签。建造区域 `[3,47)` 与动作范围 `[0,48]` 分开。
- HP 原始读数保留；HP 比例直接相除，不猜原版固定点倍率。
- 主等级、武器等级和超级等级分别编码。等级可同时进入类别与数值分支。
- 未知值转为数值时携带 availability mask；变长实体与库存另有 padding
  mask。这两类 mask 分别表示“字段未知”和“该位置没有实体”。

## 4. 可见性

当前战斗阶段明确使用 `omniscient-debug`，含陷阱与配置真值。战斗适配器拒绝其他
visibility 参数，因为动态玩家可见过滤尚未实现。战前 `phase='draft'`
已支持 `player-observable`，隐藏守军、陷阱与隐藏电塔，且不读取实时 frame。
后续战斗 actor 必须先过滤隐藏
陷阱、未触发援军与内部状态；特权 critic 单独接收额外信息。历史记忆只
使用已发生的观测、动作和回执。

## 5. 策略动作与原版执行

当前已实现动作示例：

```json
{"kind":"troop","data":4000000,"x":8.5,"y":24,"offset":0}
```

`HeadlessBattle.advance(8, actions, episode_id=...)` 按相对 tick 提交命令，
返回推进期间全部真实帧和回执。等待通过推进 ticks 表达。种类覆盖 troop、
spell、hero、ability、reinforcement、siege、unload。结构和参数检查已实现，
精确合法部署 mask 与英雄技能 readiness 尚未完整恢复，候选动作不表示
原版保证可执行。

拟采用的网络输出分解为“动作类型 → 库存引用 → 位置 → 等待长度”。自备与
援赠来源独立引用；未恢复的 native slot 保持未知。action_id、expected_tick
等更强协议尚未实现，不列作现有能力。

## 6. 训练记录与张量批次

EpisodeWriter 保存完整 scenario、版本/源码哈希、可见性、每个 16 ms tick
的二进制观测、决策和命令回执。结构化输入可由场景和 journal 重建，不必
把静态地图每 tick 重复存储。

通过 reset 的 attack_options 和 army_plan 参数加载的军队，还会分别保存
进攻条件和配队结果及哈希；二者属于训练来源记录，不改变原版状态协议。

拟采用的 batch 结构：

```text
global              [B,T,G]
static_map           [B,N_static,F_static] + static_mask
dynamic_entities     [B,T,N_entity,F_entity] + entity_mask + availability
inventory            [B,T,N_inventory,F_inventory] + inventory_mask
previous_action      [B,T,A]
policy/value targets [B,T,...]
```

B/T/N/F 表示批大小、决策序列、对象数量和特征维度，不是已经固定的网络
参数。序列构建、历史长度、决策间隔、奖励与 learner 属于训练阶段实现；
不把 destruction 原始整数直接称为百分比，也不自编星数标签。
