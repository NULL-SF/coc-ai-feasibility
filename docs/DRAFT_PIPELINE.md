> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# 战前配队输入与军队编译

已实现的链路是：本局进攻可选条件和敌方可见阵型 → DraftContext → ArmyPlan 校验 → 按实际等级编译 Scenario → 原版引擎。

这部分在 CPU 上即可构建和校验，不需要先启动一局战斗。实际守军、陷阱和隐藏电塔保留在模拟器输入中，不进入默认配队观测。配队网络、战斗 GRU 和 PPO 已在小课程实际运行，见 [训练实跑](TRAINING_SMOKE.md)。

## 1 三份数据

| 数据 | 内容 | 接收方 |
|---|---|---|
| AttackOptions | 已解锁且本次可用的兵种与实际等级、人口与槽位、英雄和装备、援军供给 | 配队模型与军队校验器 |
| DraftContext | AttackOptions 加敌方战前可见信息 | 配队模型 |
| ArmyPlan | 模型选择的类型、数量、英雄与装备引用 | 军队校验器和编译器 |
| Scenario | 完整真实防守和已选进攻军队 | 原版模拟器与调试记录 |

AttackOptions 只是每次任务传入的进攻条件，不要求建立账号系统或保存完整养成历史。

### 进攻可选条件

~~~json
{
  "schema_version": "coc-attack-options-v1",
  "task": "planner",
  "townhall_level": 11,
  "castle_level": 0,
  "capacities": {
    "army_housing": 200,
    "spell_housing": 0,
    "hero_slots": 0,
    "own_siege_count": 0,
    "reinforcement_housing": 0,
    "reinforcement_siege_count": 0
  },
  "army": [
    {"type_id": 4000000, "level": 6, "available_count": null},
    {"type_id": 4000001, "level": 6, "available_count": null}
  ],
  "spells": [],
  "heroes": [],
  "equipment": [],
  "reinforcements": []
}
~~~

planner 可以在明确提供的类型中配兵，数量受容量和可选 available_count 限制。fixed_inventory 要求每个条目提供 available_count，不能生成超出库存的军队。

所有等级统一一基。容量按本次输入约束，固定版本本数上限只用于拒绝越界，不能把上限当成真实账号进度。英雄列入可用条件表示本任务允许出战，装备须提供实际拥有的类型与等级。

没有 AttackOptions 时，attack_options_from_scenario 只从已有军队提取 fixed_inventory。它不猜未选兵种的等级；人口和法术上限取现有库存的占用总量，来源标为 scenario_inventory，不代表测出了真实兵营等级。要让模型重新规划更广的军队，应提供明确的 planner 条件。

当前支持常驻自备部队、法术、英雄、装备、宠物、英雄模式、单位援军、援赠法术及器械。使用 `training.layout_tasks.permanent_attack_profile(th)` 构建当前固定版本的完整常驻进攻条件；日历活动内容排除。

`pets` 可选条件为 `[{"type_id":73000000,"level":10}]`，等级由宠物小屋解锁上限约束。配兵输出为 `pets: [{"hero_type_id":28000000,"pet_type_id":73000000}]`；每位已选英雄最多一只、同一宠物不能重复绑定，也允许不带宠物。宠物随英雄由原生引擎部署，不另占兵营或英雄槽位。

`super_troop_limit` 表示可同时启用的自带超级部队种类上限（当前固定数据为 2）；本数、原兵种解锁等级和替代等级均从固定数据表读取。援军按接收城堡的规则单独校验，不占自带超级部队启用名额。原生 `alliance_units[].lvl` 对超级部队采用相对于最小捐赠等级的编码，编译器通过 `donation_levels.py` 显式转换，模型始终使用通常的一基实际等级。

自动配兵中自带和援军合计最多选择一台攻城机器，也可以不选。英雄参战数量受 `hero_slots` 约束，当前固定版本高本最多 4 位；候选英雄总数不等于上阵数量。大守护者的地面/空中模式通过 `hero_modes` 选择。主动技能在原生就绪时提供释放动作，装备和宠物的被动效果由原版引擎执行。

### 模型输出

~~~json
{
  "schema_version": "coc-army-plan-v1",
  "army": [
    {"type_id": 4000000, "count": 100},
    {"type_id": 4000001, "count": 100}
  ],
  "spells": [],
  "heroes": [],
  "equipment": [],
  "reinforcements": []
}
~~~

模型输出不允许 level 字段，等级只能从 AttackOptions 查出。英雄条目的 count 为 1；每位已选英雄还必须在 equipment 中给出 hero_type_id 和两件不同、已拥有且兼容的 item_type_ids。援军与自备部队使用独立数组，允许同类单位具有不同等级。

编译时检查容量、库存、解锁上界、装备归属和兼容性，再转换为原版一基军队与零基头像记录。编译返回新对象，原始阵型和防守头像不被修改；原场景的定时 actions 清空，避免旧军队脚本误用于新军队。

## 2 配队模型能看到什么

默认 DraftContext 中的 target 包含可见建筑、城墙、驻守英雄和障碍物。建筑只拷贝明确允许的类型、等级、位置、占地和可观察模式；不拷贝原生对象 ID、弹药、Hero Hall 内部列表、来源文件名或原始布局哈希。

通过固定资源表的 Hidden 属性过滤隐藏建筑，包括隐藏电塔。所有陷阱都不进入战前目标。排序依据公开属性，隐藏对象数量变化、原生 ID 变化和源数组重排不改变可见输入。

敌方援兵默认表示为：

~~~json
{
  "knowledge": "unknown",
  "units": null,
  "potential_capacity": {
    "troop_housing": 35,
    "spell_housing": 2,
    "siege_housing": 1
  }
}
~~~

容量由可见城堡等级读取；示例数字只展示结构。实际 contents 不从 defender.alliance_units 或 castle_used 读取。“未知”和“确认没有援兵”不同：默认不能用空数组表示未知。

若任务明确提供侦察结果，可单独传入 scouting：

~~~json
{
  "reinforcements": [
    {"type_id": 4000008, "level": null, "count": 1}
  ]
}
~~~

输入变为 knowledge=scouted，未知等级仍保持 null。明确已知空守军使用 reinforcements=[]。这份知识由任务显式提供，不因模拟器中恰好保存了实际援军而自动产生。

当前 player-observable 只认证战前 draft 阶段。战斗中的动态可见性、陷阱触发和援兵显露事件尚未完整接入；现有战斗观测仍为 omniscient-debug，不能把完整 observe() 调试包直接当作玩家观测。

## 3 Python 接口

~~~python
from coc_battle import (
    build_draft_context, compile_army_plan, HeadlessBattle,
    attack_options_from_scenario, army_plan_from_scenario,
)

# scenario 是环境完整输入，attack_options 是本次明确可选条件。
context = build_draft_context(scenario, attack_options)
# 配队模型只接收 context。
army_plan = draft_policy(context)

# 编译器在环境侧运行；不要把 compiled 发回配队模型。
compiled = compile_army_plan(scenario, attack_options, army_plan)

with HeadlessBattle() as env:
    obs = env.reset(
        scenario, attack_options=attack_options, army_plan=army_plan
    )
    public_context = env.draft_context()
    # 后续仍使用 env.advance(...)，本局不提供任意改库存的动作。
~~~

draft_policy 在这个通用示例中表示策略调用；当前小课程模型学习两种兵的 7 种人数配比，通用多兵种策略仍需扩展。手动军队可以直接生成 ArmyPlan：

~~~python
options = attack_options_from_scenario(scenario)
plan = army_plan_from_scenario(scenario)
compiled = compile_army_plan(scenario, options, plan)
~~~

统一结构化入口也可使用 build_structured_input(scenario, phase='draft')；它不需要 frame。默认 battle 阶段保持原 v1 调试输出，要求真实 frame；传入 visibility='player-observable' 仍会拒绝，避免误标动态观测。

## 4 隐藏守军采样

sample_defender_reinforcements 在环境侧从显式候选中加权抽取：

~~~python
from coc_battle import sample_defender_reinforcements

sampled = sample_defender_reinforcements(
    scenario,
    [
        {"weight": 1, "units": []},
        {"weight": 2, "units": [
            {"type_id": 4000000, "level": 1, "count": 5}
        ]},
    ],
    seed=42,
)
~~~

所有候选先检查实际防守城堡容量和接收等级，再抽样；无效候选会明确报错，不静默剔除。候选为空守军是允许的。返回新 Scenario，兵种与等级只改变环境真实守军；同一可见阵型的 DraftContext 保持一致。候选权重由训练任务给定，不是已测得的真实玩家分布。

seed 控制 Python 侧候选抽样，不表示恢复了原版游戏 RNG seed。默认导入和加载不自动抽取守军。

## 5 HTTP 和离线入口

| 接口 | 功能 |
|---|---|
| GET /api/draft-context | 当前场景的安全战前输入，默认只用现有进攻库存 |
| GET /api/structured-input?phase=draft | 同一安全战前输入 |
| POST /api/draft-context | 请求体可含 scenario、attack_options、scouting；省略 scenario 使用当前场景 |
| POST /api/army-plan/compile | 明确给出 attack_options 和 army_plan，返回 environment-truth 标记的完整 Scenario，不创建或保存对局 |

编译接口属于环境工具，不是 actor 观测接口。现有 /api/scenario、/api/export、默认 /api/structured-input 与调试数据仍包含环境真值，模型数据加载器须按阶段选择。

JSONL worker 新增 draft_context 操作。携带 scenario 时可在 reset 前生成配队输入；reset 操作可同时携带 attack_options 和 army_plan，加载已校验军队。

离线 CLI：

~~~bash
.venv/bin/python tools/build_draft_context.py \
  --scenario android-runtime/input-levels-audit/mixed-scenario.json \
  --output /tmp/coc-draft-context.json
~~~

可选 --attack-options 和 --scouting。编译时同时给出 --army-plan 与 --compiled-output，公开 context 和环境 Scenario 使用不同文件，CLI 拒绝覆盖任何输入文件。

## 6 验证

~~~bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tools/verify_draft_pipeline.py --native
~~~

核对隐藏援兵、陷阱、隐藏电塔、原生 ID 与布局顺序变化后的输入不变性；检查实际等级、容量、库存、装备与来源；原版核对军队等级、双方真实援军、部署命令和逐 tick journal 回读。

审计位于 [draft-pipeline-audit/summary.json](../android-runtime/draft-pipeline-audit/summary.json)，包含安全输入、进攻条件、ArmyPlan、编译后的环境场景以及源码哈希。通过 reset 传入的进攻条件和配队结果随 EpisodeWriter 单独落盘并记录哈希。原始阵型数据入口和用户保存配置不因构建配队输入而改变。
