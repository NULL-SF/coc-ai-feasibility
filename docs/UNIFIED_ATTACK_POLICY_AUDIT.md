> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# 统一策略实现复核（2026-11-22）

**版本说明：下文记录v1历史核验。当前采用v2：每个普通战斗action执行正常原版tick并推进1tick后才反馈；wait(X)推进Xtick。v1零tick中途反馈及试跑已被替代，不能当作当前训练协议。当前契约见UNIFIED_ATTACK_POLICY_PLAN第15节，证据目录为runs/unified-tick-v2-20261122。**

结论：本次核查发现新入口没有完整接回之前的训练效率优化，已修复。动作协议与原版交互的重点检查通过；推荐单卡推理、四卡学习。奖励保持 `2*stars+destruction/100`，未启动新的长期训练，未修改旧训练监控指针。

覆盖版本固定为 APK 18.647.5，最高18本的全部常驻目录。此处“全部”指该原版库支持的常驻内容，活动以及新版19本/Squads不属于这份覆盖结果。

## 协议与行为

| 约定 | 实现与证据 |
| --- | --- |
| 统一三个输出头 | 共享实体编码、状态Transformer及自回归解码；ChoiceHead复用于操作与条件字段，QuantityHead管数量或等待tick，PositionHead管坐标。没有阶段独立actor、value head或主动结束action。 |
| 合法前缀与阶段mask | 兵/法术/英雄/装备/宠物可交替选配；允许合法不满配开战。开战一次后关闭全部选配操作，战斗候选由真实剩余手牌、技能状态和原版预算生成。 |
| 数量、英雄与归属 | 数量受容量、库存和原版同tick预算限制；各本英雄参战槽、唯一宠物归属、装备兼容性、自有/援军共享唯一攻城配置受约束。全本位候选、归属及容量单测通过。 |
| 原版只在选配结束引入 | CPU worker在start_attack之后才调用native factory，届时才创建HostBionicService及HeadlessBattle；后续回合复用运行时，但仍只在选配结束reset。另有工厂调用顺序测试。 |
| 1tick与同tick操作 | 命令调用完整原版管理器但不推进clock；每次执行后刷新原版状态。wait最小1tick，原版准备初始化8tick不是决策步长。六位常驻英雄均实测部署后立即同tick激活兼容装备技能，clock保持8。具体装备仍须满足原版就绪条件。 |
| 位置mask | 普通部队、英雄、攻城及召回再部署使用原版部署区域；法术使用战场施法区域。真实SpatialObserver测试明确验证两种mask不同。无位置字段的技能不采样坐标，也不计算坐标损失。 |
| 召回与再次部署 | 原版召回组加入手牌，候选数量与成员来自反馈。女王+独角兽+技能召唤物、捐赠部队分别实测召回再部署，保留原生对象ID；已用技能不重置、没有再次普通部署英雄或释放援军的候选。原版将召回的捐赠单位放入army组，本层遵从其实际反馈，不凭初始来源改写。 |
| 特殊行为 | 沿用上一轮214项常驻原版命令、43件装备逐tick激活、召回/传送/两次复活/自然结束、镜像克隆输入与宠物行为证据。战斗效果由原版库执行；命令受理与效果生命周期证据分别保存。 |

先前原版覆盖证据在 `runs/unified-implementation-20261122/` 与 `runs/full-attack-coverage-20261122/`。本轮针对新增疑问的证据在 `runs/unified-audit-20261122/`，不把先前目录测试写成本轮重新执行。

## 修复的效率缺口

原新入口的act_batch仍逐条推理，采样串行，多GPU更新也没有并发；仅有多设备接口不足以继承旧优化。现在：

- 32个持久CPU worker通过集中actor真正合批，选择前缀、变长实体和不同空间mask均支持批处理；每回合独立RNG，批次padding不改变其采样流。
- 静态侦察只构建一次；实体及条件候选一起数值化、共享重复定义并以连续数组传输。重放直接复用actor当时收到的快照，不再另造一份观察。
- 重放窗口64，跨四轮复用参数无关输入；类型化张量和actor原始张量缓存各有128MiB上限，更新结束清理，不跨优化步骤复用带梯度的学习结果。
- 多GPU学习并行计算各分片，参数和梯度批量传输与汇总，减少逐字段CPU同步；保留未使用参数的grad=None语义。
- 标量参考与合批的动作概率、梯度，独立RNG，以及缓存前后连续Adam更新均有等价性测试。旧ProcessRollouts默认worker路径不变。

67项相关回归通过。真实32回合633个决策在cuda:0/1/3/4完成四轮GRPO更新，最大采样/重放logp误差为3.8147e-6，梯度范数0.40924，四组优势均非零方差，缓存实际命中；更新用时4.83秒。该用时是一次真实更新记录，不作为独立的学习吞吐对比。正式CLI另以2个worker、2张学习卡跑完采样、四轮更新和checkpoint写入。

## 单卡与四卡推理复测

沿用历史完整采样口径：32个CPU worker、32回合、每阵型8个采样、两组阵型，固定同一权重与每回合RNG；两种模式先预热，再按ABBA顺序比较。计时包括选配、战斗、进程通信和权重同步。四卡指四个完整策略副本按组分配任务，不是把一次前向切到四卡。

| 推理配置 | 两组采样秒数 | 平均秒数 |
| --- | --- | --- |
| 1卡 | 7.292 / 10.454 | **8.873** |
| 4卡 | 10.691 / 11.872 | **11.282** |

四卡耗时增加27.1%，吞吐下降21.4%，两组生成选配一致、所有测量回合无命令拒绝，四张卡均实际承担推理。结论仍为单卡推理，训练可用四卡并行；默认入口因此只用主卡推理。两组阵型及当前早期checkpoint的结论不代表后续所有策略的速度，可用同一脚本再次复测。

```bash
PYTHONPATH=. .venv/bin/python tools/benchmark_unified_inference.py
.venv/bin/python -m training.unified_run \
  --output runs/unified-fresh \
  --catalog runs/full-attack-coverage-20261122/catalog-permanent.json \
  --workers 32 --inference-batch 32 --replay-window 64 \
  --device cuda:0 --inference-devices cuda:0 \
  --learner-devices cuda:0 cuda:1 cuda:3 cuda:4
```

机器可读索引：`runs/unified-audit-20261122/audit-report.json`。详细记录包括same-tick-heroes.json、recall-audit.json、regressions.log、parallel-update.json、cli-final/metrics.jsonl与inference-benchmark.json。

## 启动前复核与新架构试跑

再次对照原先讨论的实体输入、三头条件动作、配兵/战斗状态机、英雄参战槽、装备与唯一宠物、攻城数量、超级部队限制、原版生命周期、同tick控制、1tick等待与两类空间mask，本轮网络和原版绑定与已验证版本一致。67项回归再次通过。新增启动流程变更集中在unified_run与unified_learner，没有替换原版行为实现。

启动前补齐以下实验记录：累计优化器step随checkpoint保存/恢复；批次与优化器step分别报告；初始随机策略与最终批次均检测；状态原子写入，异常写明失败；训练逐轮打乱遍历阵型，验证从训练本位比例选择固定64例。CLI真实续跑从第1批/4步恢复到第2批/8步，验证没有遗漏累计计数。

旧运行预算的最终核对以Adam持久状态为准：迁移前201批已有804步，迁移后新增3292步，最终109个常用参数的step均为4096。另一个非每次参与训练的参数step较少，不能拿它当全局计数。因此旧训练实际完成4096步，监控显示3292/4096是未累计迁移前历史。之前对话中“预算尚未完成”的解释已纠正。末段992批仍创验证新高，不能据此声称收敛；转向新结构的理由是旧预算已完成和新结构已准备好。

新试验为 `runs/unified-three-heads-pilot-20261122/`：随机初始化2444059参数，不加载旧权重或优化器；32批×32场=1024场，最多128次实际优化器更新；单卡推理、四卡学习、32CPU worker、重放窗口64、奖励不变。367个训练阵型与64个固定验证阵型，初始基线后每8批检测并保存best。32批是首轮试跑预算，尚不用于判断新旧结构最终优劣。

机器读入口为 `runs/current-unified-run.json`，运行状态由新目录的status.json发布；最终结果写summary.json。启动前完整复核见 `runs/unified-audit-20261122/prelaunch-review.json`。旧训练结果和监控指针保留。

## 同tick的补充核验

`tools/audit_unified_tick_order.py` 补验正常原版mode tick，而不是分别手动flush两次：将英雄部署和技能以offset0一起入队，只调用一次正常advance(1)。六位英雄均记录两条指令在clock8执行、返回0，推进后clock9且ability_used为真。此证据证明固定APK原版战斗引擎的同tick顺序命令语义，不代表已测量Android触控UI最快输入间隔。

召回另测为clock24施法、clock77才出现召回组（53tick延迟）；整个待生效阶段都无再部署候选。到clock77后可以在该tick再部署。不得将“召回完成当tick可以再放”描述为“施放召回法术当tick立即再放”。结果在 `runs/unified-audit-20261122/tick-order.json`。
