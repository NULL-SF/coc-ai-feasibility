# 最终修正 V2：网络层、观测建模与训练数学合同

本文面向实现模型、复现实验或改造网络的开发者。对应冻结目录 `releases/corrected-v2-20261129/runtime/`，不是把历次 V3 提案合并成一个并不存在的网络。层清单由交付检查点严格加载后导出，见 [机器可读结构清单](evidence/model-layer-inventory.json)。

## 1. 总览与复现边界

| 项目 | 最终交付 |
|---|---|
| actor | UnifiedAttackPolicy / UnifiedPolicyConfig |
| 参数 / 可训练参数 | 2,444,067 / 2,444,064 |
| 隐藏维 D / 注意力头 / 每头维度 | 128 / 4 / 32 |
| 全局 Transformer encoder | 3 层，pre-norm，FFN=512，GELU，dropout=0 |
| 条件 Transformer decoder | 2 层，pre-norm，FFN=512，GELU，dropout=0，末尾 LayerNorm |
| 输出模块 | choice、quantity、position，条件自回归 |
| 数值 | FP32；关闭 TF32；无 dropout 随机性 |
| 时序 | 无 RNN、无跨决策 hidden state、无过去动作历史 token |
| 空间 | 实体坐标 + 全局注意力 + 位置查询；无独立 CNN/空间网格 token 分支 |
| actor 共享 | 配兵和战斗使用同一网络，以阶段和当前观测区分 |
| critic / value / 独立 ref actor | 均无；evaluate_batch 返回的零占位不是价值网络 |

模型 manifest 包括架构、观测注册表及动作协议。恢复时逐项相等检查，不仅检查张量形状。动作协议字符串 `coc-unified-attack-v3` 是接口版本，并不表示加载了 V3 神经网络；最终 V2 manifest 没有 `network_version` 字段，工厂据此构建旧 actor。

三个被冻结的参数是 choice/quantity/position 各自打分 bias 的公共标量偏置：它给同一次 softmax 的全部选项加同一常量，不改变分布，保留状态槽用于检查点兼容。

## 2. 记号与输入边界

令 B 为一次神经计算内的观测数，R_i 为第 i 个观测的根节点数，N 为这些根递归展开、去除相同计算后的节点数，A 为属性记录数，L 为当前动作前缀长度，K 为某一步合法候选数，P 为合法空间格数。

一个观测包含：

- `phase`：draft 或 battle。
- `typed_entities.entities`：当前可观测实体根。
- `typed_entities.resources`：手牌/资源根，召回组也进入这里。
- `typed_entities.context`：一个全局上下文根。
- `typed_entities.operations`：候选操作所需的对象表示；候选节点由 choice 编码路径使用，并非全部再独立添加为场景根。
- `legal_actions`：由观测与协议构建的动作签名树、数量上限与位置 mask。
- `context` 与 `command_budget`：额外控制数值。

进入全局 memory 的根顺序是 entities + resources + context；再在最前面增加 scene token。padding 后 memory 形状为 `[B, 1+max(R_i), 128]`，encoder 和 decoder cross-attention 都携带有效位 mask。

实例编号、资源引用和召回 group index 用于关联和执行，不作为连续数值特征。类型 ID 则通过固定词表映射成 embedding 索引，具有模型语义。未知字段不是自动哈希到某个神经桶：key_id 与字段名必须匹配注册表，超出容量报错。

当前注册表：1,575 个类型、486 个字段键、920 个类别、8 种 kind、41 种 role、3 种状态（known/unknown/not_applicable）、3 个属性分支（static/configuration/dynamic）。这是本次导出时的计数，不是任意 JSON 支持承诺。

## 3. 字段编码：key、value、status 如何共同决定表示

### 3.1 embedding 与小网络尺寸

| 模块 | 形状 / 层 |
|---|---|
| types | Embedding(1576,32)，0 为 padding/无类型 |
| keys | Embedding(1024,32)，0 为 padding |
| categories | Embedding(2048,32)，0 为 padding |
| kinds / roles | Embedding(8,8) / Embedding(41,8) |
| status / value_types | Embedding(3,8) / Embedding(4,8) |
| vector_positions | Embedding(64,32) |
| numbers | Linear(1,32) → SiLU → Linear(32,32) |
| attribute | Linear(80,128) → SiLU → Linear(128,128) → LayerNorm(128) |
| base | Linear(68,128) → SiLU → Linear(128,128) |
| 每个 branch / child_encoder | Linear(130,128) → SiLU → Linear(128,128) |
| attribute_gate | Linear(128,128) |
| fusion | Linear(640,128) → SiLU → Linear(128,128) |
| output_norm | LayerNorm(128) |

### 3.2 单个属性的 80 维输入

数值和布尔值先经共享 `numbers` 得到 32 维；类别值经类别 embedding 得到 32 维。未知/不适用状态的 value 表示清零，但状态 embedding 本身保留，因此未知 hp 不等于已知 hp=0。

对于向量值 `v=(v_0,...,v_{m-1})`，每个分量经过相同数值 MLP，再做逐维位置调制：

```text
z_j = numbers(v_j) ⊙ (1 + tanh(vector_positions[j]))
z_vector = sum_j(z_j) / sqrt(max(1,m))
```

向量槽位容量为 64；不把超过索引范围的内容静默截断。

字段向量为：

```text
a = attribute(concat(key_embedding[32], value_type[8], status[8], value[32]))
# concat = 80；a.shape = [128]
```

同一 key 共享 key embedding，所有数值共享 numbers，全部字段共享 attribute MLP。不是每个 hp 单独一套网络，也不是每个字段有一个独立专家。相同 hp 值与相同状态产生相同属性向量；但所属对象类型、角色、其他属性、子对象和后续注意力会使最终对象表示不同。

`hp` 与 `max_hp` 是不同键；公开数据表中 `Hitpoints` 与运行时 `hp` 也不能仅凭人类语义相近就宣称完全同键。是否归一化/转换以及单位由 schema/观测构建器决定。numbers MLP 不再自动给所有输入统一做一遍标准化。

### 3.3 base 的 68 维来自哪里

```text
type embedding 32 + kind embedding 8 + role embedding 8
+ 10 个基础字段 × (数值 1 + known 位 1) = 68
```

10 个基础字段为 x、y、level、hp、max_hp、hp_fraction、width、height、velocity_x、velocity_y。基础字段可同时出现在属性记录中，因此 base 是一个显式的快捷输入路径，不是先删除这些字段再仅编码其他字段。

## 4. N 个字段如何聚成一个对象

分别对 static、configuration、dynamic 三个分支聚合。对分支 b，有 n_b 个字段向量：

```text
p_b = sum(a_j) / sqrt(max(1,n_b))
u_b = branch_b(concat(p_b, log1p(n_b), 1[n_b>0]))  # 130 → 128
u_b = u_b * 1[n_b>0]
g = 1 + tanh(attribute_gate(base))                 # 128维逐位门，取值(0,2)
u_b = u_b ⊙ g
```

求和和计数本身无参数；分支 MLP、owner gate 和最终 fusion 有可学习参数。不是对属性先做 Transformer，也不是对字段逐个调用独立神经网络。不同分支的三个 MLP 各自有参数。

子对象先按相同规则完整编码，再对本对象的直接子对象求和除以 sqrt(子对象数)，拼接计数和非空位，经 child_encoder 得到 c。无子对象时 c=0。最后：

```text
h_owner = LayerNorm(base + fusion(concat(base, u_static, u_configuration, u_dynamic, c)))
# concat 5×128=640；输出 [128]
```

父子关系由递归归属保留：英雄装备/武器等先进入所属对象，而不是混在场景的一个无归属字段袋中。类型与 role 也参与 base。

这是学习压缩，**不保证任意两组不同属性一定映射成不同向量**。完整传入受支持观测和“128 维表示可逆、不丢信息”不是同一个数学命题；求和及有限维压缩不具备一般的无碰撞证明。

## 5. 召回英雄的完整路径

以实际 `UnifiedBattle.observation()` 的 recalled_groups 分支为准，而不是虚构一个任意 JSON 结构：

```text
resource: recalled_group
├─ source / remaining_count
├─ unit: 英雄
│  ├─ level / hp / max_hp
│  ├─ ability_ready / ability_used / ability_may_become_ready（存在时）
│  ├─ runtime_attributes(unit)
│  ├─ public_definition(英雄类型, 等级)
│  │  └─ 注册的公开定义与其递归子配置
│  └─ runtime_children(unit)
└─ unit: 其他被召回单位……
```

先编码最深层定义与运行时子对象，逐层得到英雄向量，再与同组其他单位聚为召回资源向量。该组同时进入场景 resources 和 `redeploy_recalled` 的 group 候选 token，因此既能影响全局场景，也能影响“选哪组”的分数。

group index 和 source 区分实际执行目标，但 index 本身不当数值特征。只换 group index、不换内容，候选表示不应改变；改变英雄 hp 应改变表示。已有验证见 `tests/test_recall_policy_input.py`。召回释放本身数量字段不激活，位置激活；“组内有多个单位”不等于通过数量头选择释放其中几个。

法术的公开召回属性与实际已召回单位组是不同对象，不把“有召回法术定义”当成已经输入了某个具体英雄的运行时状态。运行时是否提供装备、能力等细节，受观测合同控制。

## 6. 从对象向量到全局 memory

9 维控制特征的**源码准确顺序**：

```text
is_battle,
command_budget / 100,
clock / 16000,
clock_is_known,
remaining_seconds / 210,
remaining_seconds_is_known,
is_preparation,
super_troop_limit / 2,
active_super_types / 2
```

control MLP 为 9→256→128，中间 GELU。scene token = 学习参数 scene + 2 类 phase embedding + control MLP。phase 因而也在 scene embedding 和控制数值中体现。

把 scene 与根向量一起输入 3 层全局 encoder。每层为 pre-norm 自注意力（D128、4头）和 pre-norm FFN（128→512→128，GELU），各带残差；dropout=0，没有额外 encoder 末尾 norm。

没有给实体集合增加序号位置 embedding。实体的地图位置通过坐标等观测属性表达；同样排列实体根会相应排列 memory token，scene 的集合融合具有相应的置换结构。不要把它理解成没有空间输入。

## 7. 解码器与合法候选树

字段词表为 operation、source、resource、equipment、pet、hero、mode、group。11 个 field embedding 槽包含 8 个字段和后续 quantity/position 等保留查询槽。

候选 token = TypedEntityEncoder(candidate.node) + field embedding；operation/source/mode 另加各自的 embedding，随后 prefix LayerNorm。对象 encoder 与场景前端确实共享同一模块和参数。

对每个当前字段：将已选候选 token 前缀与“query参数 + 当前字段embedding”拼成 `[B,L+1,128]`，经过两层 decoder。每层包含因果 self-attention、对全局 memory 的 cross-attention、FFN；取当前查询位置输出作为本字段 context。前缀顺序由字段语义和因果关系体现，没有另加通用序号位置编码。

候选树用前缀过滤合法叶签名，并将当前层 `(field,value)` 去重。它不是把“兵种×数量×所有坐标”的全部笛卡尔积提前展开。一个字段的概率归一化只发生在该前缀下的合法候选集合。

## 8. 三个输出模块的逐层结构

### 8.1 ChoiceHead

通用 `mlp(in,D)` 为 Linear(in,256) → GELU → Linear(256,128)。choice 的 query/key 均为 128→256→128，外加 Linear(128,1) 的候选偏置：

```text
score_i = dot(key(candidate_i), query(context)) / sqrt(128) + bias(candidate_i)
p_i = softmax(score over legal current-field candidates)
```

先 operation，再按该操作需要的 source/resource 等逐字段采样。不是所有操作都有完全相同的字段链。

### 8.2 QuantityHead

候选数量为整数 1…M。每个数量 n 的 5 维输入：

```text
[n/2048, log(1+n)/log(2049), n/M, M/2048, is_wait]
```

经 5→256→128 形成数量 key；context 经 128→256→128，使用点积/√128+偏置打分。mask 排除超过当前合法 M 的 padding 数量。

普通部队/法术数量只对同一资源、同一位置生效。英雄、攻城器械等数量固定操作，以及技能等不需要数量的操作，不采样数量分布，不把它计入 logp/entropy；内部用 n=1 的数量 embedding 延续前缀。wait 的 n 直接表示 n 个原生 tick，最大值由本次观测的剩余时间及 maximum_wait 限制，通常上限 2048。不是 8×2^n 档位。普通战斗动作完成后推进1 tick再反馈；开战前8 tick为warmup，并非每步等待单位。

### 8.3 PositionHead

只对需要位置的操作激活。最终编码是 `half100-offset256-v1`：100×100 半格 mask + 每轴 256 档原生细偏移。

1. 取 mask 中为真的 cell；合法集合长度为 P。
2. 对 cell 中心构造归一化二维坐标：`((col+.5)/100, (row+.5)/100)`。
3. 坐标经 2→256→128 MLP，作为 query 对场景 memory 做 4 头 cross-attention。
4. `local = LayerNorm(q + attention(q,memory))`，用两个 128→256→128 MLP 的点积和偏置计算 cell 分数。
5. 选中 cell 后拼接 pctx 与 local（256维），经 256→256→128 MLP 得到 offset_context。
6. x 偏移：128→256→256；采样 dx∈[0,255]。
7. y 偏移：拼接 offset_context 与 Embedding(256,128)[dx]，经 256→256→256；采样 dy∈[0,255]。

坐标还原为：`x=(col*256+dx)/512`、`y=(row*256+dy)/512`，单位为游戏 tile。因此不是只能在 100×100 个格中心部署。mask 的每个半格内部偏移都属于该半格；回放仍校验落点。

位置查询按最多 1024 个格分块，避免一次构造过大中间张量。这是位置头内部的空间查询，不是额外的地图 CNN。padding 的 cell 被 mask，不进入分布。

### 8.4 真实依赖顺序和联合概率

```text
π(a|s) = Π_t π(choice_t | s, previous_choices)
         × π(quantity | s, complete_choices)                         [激活时]
         × π(cell | s, choices, quantity)                            [激活时]
         × π(dx | s, choices, quantity, cell)                        [激活时]
         × π(dy | s, choices, quantity, cell, dx)                    [激活时]
```

logp 为上式激活项 log 概率之和。实现返回的 entropy 是这条已采样条件路径上的各分布熵之和；不是精确枚举所有可能前缀得到的整个联合分布熵。

例如仅假设当前A、B选择分数相同，各占0.5；A只有合法数量1，B有合法数量1…5且数量分数相同，则P(A,1)=0.5，每个P(B,n)=0.1，B的数量边缘和仍为0.5。数量选项更多不会仅因合法数量数目就把B的选择边缘概率乘大。此例解释条件概率，不是保证最终V2随机初始化的全部分数相同。

最终 V2 没有 V3 的并行三头，也没有 V3 的特殊零 logits 均匀初始化合同。若当前字段分数相同，当前合法选项等概率；这不保证不同深度/分支下的每个完整叶动作全局等概率。

主要 act()/evaluate_batch() 使用 `_batch`：按 qactive/spatial 分组，只为需要数量/位置分布的样本计算对应分布；但 qctx 的条件decoder查询仍对整个batch执行，不能声称未激活数量时完全零开销。文件中的 `_single` 参考路径存在无关头占位前向，不能据此断言公共批量入口总在计算完整无用数量/位置分布。

非法回放候选、数量、位置或签名报错，不使用事后裁剪来伪装原动作概率。已采到的合法动作仍须由原生执行返回判断是否成功；协议合法性不意味着游戏的全部时序反馈都可忽略。

## 9. 参数分配

| 模块 | 参数数 |
|---|---:|
| backbone（递归前端、控制、phase/scene、3层encoder） | 1,083,936 |
| decoder（含末尾norm） | 529,408 |
| choice_head | 131,969 |
| quantity_head | 100,481 |
| position_head | 593,793 |
| fields / operations / sources / modes / prefix_norm | 4,352 |
| 根级 query 参数 | 128 |
| 合计 | 2,444,067 |

完整 embedding、MLP、Transformer 权重和 187 个 state_dict 张量形状见 [结构清单](evidence/model-layer-inventory.json)。前端/encoder/decoder/位置头的开销不应仅按参数数目判断：候选数量、实体数量、动作链长度和空间查询数直接决定每批实际计算。

## 10. 训练目标：group-relative + PPO，不是带 ref 的 RLHF

每批 4 组、每组同一阵型采样 8 局，共32局。组内奖励：

```text
R_i = 2 * stars_i + destruction_i / 100
A_i = (R_i - mean_group(R)) / max(population_std_group(R), 1e-6)
r_t = exp(logπ_current(a_t|s_t) - logπ_sampled(a_t|s_t))
L_t = -min(r_t*A_i, clip(r_t, 0.8, 1.2)*A_i) - 0.003*entropy_t
```

每局等权；局内 draft/battle 两个存在的阶段等权；阶段内按决策数平均。即每个有效决策权重为 `1 / (batch_episodes * active_phases_in_episode * decisions_in_this_phase)`。这和对全部 token 简单平均不同，防止长决策链自动主导梯度。

每批4轮PPO更新；Adam，backbone lr=2e-5，其余参数 lr=6e-5，grad norm clip=.5。每次更新前所有 learner 分片使用同一份参数，分片梯度按上述全局权重求和，再执行主优化器更新。没有额外 value loss、GAE 或独立冻结 ref 网络。

数值诊断 `delta=logp_current-logp_sampled`，KL 估计为 mean(exp(delta)-1-delta)。首次同参回放 FP32 max|delta| 阈值1e-3，检测采样/回放一致性。它与参数更新后的策略漂移是两件事。交付配置 target_kl=None，不用该值早停；异常会记录失败状态，不默默放宽概率合同。

训练日志的 batch 与 optimizer steps 不同：正常情况下一个32局采样批含4次优化，交付 final batch1024 对应4096次优化。

## 11. 并行、缓存、仍存在的循环

- 同一递归深度的节点通过张量批量编码；属性分支通过 index_add 聚合，保留子边和根出现次数。
- tensorizer 把静态定义、属性数组、边和深度计划准备为连续数值结构，避免 IPC 中传递大量细碎 Python/NumPy 对象；节点内容可去重，内容碰撞还检查 descriptor。
- 训练缓存只持有不可变原始输入/索引与张量，不跨参数更新缓存有梯度的激活图。
- 推理的根向量缓存包含参数地址及 `_version`、精度状态等签名，参数改变使缓存失效；容量4096。
- 公共批量 actor 将多个观测 pad 后一起进入 encoder/decoder；候选、数量、空间长度不同的部分使用合法位 mask。
- 最终 typed encoder **仍使用 `outputs.index_copy` 在各深度写回**；不把历史 V3 中讨论的去除整表复制当成已纳入最终 V2 的事实。
- Python 对观测、字段前缀、深度与位置块的控制循环仍存在；“同深度批处理”不等于完全没有 for 循环。
- 原版引擎 worker 各自持有运行时；GPU推理集中批处理，学习可多卡。worker数、推理batch、逻辑replay window、每卡microbatch是四个不同概念。

交付参数：32 worker，推理batch32，等待合批窗口.003秒，逻辑replay window256，各学习卡microbatch32。OOM可缩小实际回放microbatch重算整分片，并清除失败梯度；这属于运行容错，不改变配置中记录的默认32。

### 计算量随输入变化

令场景根数为R：全局自注意力的两两关系随R²增长；位置cross-attention随合法格数P与memory长度R的乘积增长，分块1024主要降低峰值中间存储，不把总查询数降成1024。对象前端随属性/子边数量和递归深度变化。条件decoder会按已选字段前缀反复查询，不把“三个输出模块”理解成一次并排吐出全部独立结果。采样秒、优化秒和摊销每动作推理时间因而既受实现影响，也受实体数、合法候选与决策链长度影响。

## 12. 信息覆盖、事实修正与实验结论

完整含义是“观测合同覆盖的字段被送入模型”，不是“原生引擎所有内存与任意JSON都输入”。注册的公开定义、已知位、运行时补充和可见性限制都要一并检查。经济、展示和账号成长等非战斗字段按 schema 排除；不向模型注入所有隐藏战斗规则。

攻城器械、援军与释放排他、永王模式切换、召回组、守护者等具体事实修正，逐条见 [24组修正矩阵](FACTUAL_CORRECTIONS.md)。数据来源、367/64划分、同族跨split例外和重建差异见 [数据构建](DATASET_BUILD.md)。

V3 的共享专家、内部Transformer、空间金字塔/可学习池化、并行头和初始化方案，在不同阶段试验过，但不是当前冻结组合。为何回到修正 V2，应看 [实验曲线](EXPERIMENT_RESULTS.md) 与 [改动去留](CHANGELOG.md)。结论是没有获得稳定超过基线的交付候选，不能由此证明全部空间编码或所有统一编码普遍无效。

选中快照 batch960 在固定64验证阵型上61个三星（95.31%）；末段9次验证平均85.94%。这是参与选择的验证集，不是独立测试集；没有实现100%三星。

## 13. 源码阅读顺序

1. [policy.py](../releases/corrected-v2-20261129/policy.py)：manifest构造、严格加载、FP32。
2. [entity_schema.py](../releases/corrected-v2-20261129/runtime/coc_battle/entity_schema.py)、[entity_observation.py](../releases/corrected-v2-20261129/runtime/coc_battle/entity_observation.py)：哪些事实进入模型。
3. [typed_entity_tensorizer.py](../releases/corrected-v2-20261129/runtime/training/typed_entity_tensorizer.py)、[typed_entity_encoder.py](../releases/corrected-v2-20261129/runtime/training/typed_entity_encoder.py)：对象图与128维向量。
4. [unified_policy.py](../releases/corrected-v2-20261129/runtime/training/unified_policy.py)：memory_batch/context_batch/_batch 是公共批量路径。
5. [unified_actions.py](../releases/corrected-v2-20261129/runtime/coc_battle/unified_actions.py)、[unified_battle.py](../releases/corrected-v2-20261129/runtime/coc_battle/unified_battle.py)：合法集合、原生命令与反馈。
6. [unified_learner.py](../releases/corrected-v2-20261129/runtime/training/unified_learner.py)、[unified_process_rollout.py](../releases/corrected-v2-20261129/runtime/training/unified_process_rollout.py)：优化器、组相对优势与采样。

模型结构可以在安装后直接查看：

```bash
.venv/bin/python -c "import sys;sys.path.insert(0,'releases/current');from policy import load_policy;m=load_policy('cpu');print(m);print(m.parameter_counts())"
```

运行 `.venv/bin/python tools/inspect_delivery_model.py` 可以重新生成当前实际模型的层与状态张量JSON（默认写入 runs/model-layer-inventory.json）。

改网络前先从当前源码与检查点建立可重复的对照；本交付没有自动启动架构搜索。
