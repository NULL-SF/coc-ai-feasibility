# 历史台账快照：不代表当前启用状态

最终状态以[交付说明](../DELIVERY.md)为准；文内runs路径是本地证据索引，GitHub精简包不含全部原件。

# V2→V3全部改动与试错台账

更新时间：2026-11-25T20:41:36.151810+08:00

基线明确为：完整V2网络及原输出头，加全部事实修正。V2编码＋V3输出协议是另一个对照，不能混称完整V2。

当前证据支持“恢复前端不足以恢复完整V2学习效率”，尚未定位唯一原因。以下无收益指在已测窗口未显示实用改善，不是证明永远无效。

比较采用同一64阵型、匹配批次的完整验证曲线，并单独检查训练曲线；不以最佳单点代替曲线。多数只有单种子，暂不作严格因果归因。

## 架构与训练试验

| 改动 | 内容 | 当前结论 | 证据目录 |
|---|---|---|---|
| 完整修正规则V2 | 原编码、3层全局融合、原条件输出头 | 主基线；完整1024批已完成 | [v2-factual-corrections-20261125](../../runs/v2-factual-corrections-20261125) |
| V2编码＋当前V3协议 | 仅恢复编码和全局融合，保留当前候选解码、输出头及概率 | 运行中；早期完整曲线仍落后主基线 | [v2-full-v3-protocol-control-20261125](../../runs/v2-full-v3-protocol-control-20261125) |
| 分支内部Transformer | 各类编码后先内部交互再全局融合 | 已移除；未见保留理由，不能从非单变量历史归因 | [v3-global3-no-branch-interaction-20261124](../../runs/v3-global3-no-branch-interaction-20261124) |
| 空间分支 | 50×50、50→10汇聚、直接10×10；普通/可学习加权汇聚 | 都曾探索；当前无空间分支，独立收益尚未证明 | [v3-spatial10-audit-20261123](../../runs/v3-spatial10-audit-20261123) |
| 共享递归属性编码 | 字段键/值/类型/状态共享，手牌/实体/全局复用 | 工程统一；V2本来也有共享及递归，不能称V3独有 | [v3-shared-frontend-20261124](../../runs/v3-shared-frontend-20261124) |
| 紧凑语义树 | 减少包装层，保留属性、关系、顺序、状态 | 原型验证；未单独证明训练收益 | [v3-semantic-compact-20261124](../../runs/v3-semantic-compact-20261124) |
| V2核心＋完整细节混合 | 额外细节残差和融合 | 64批未改善，未采用 | [v3-learning-goal-20261124](../../runs/v3-learning-goal-20261124) |
| 统一ObjectCore V6 | 基础属性直达＋完整递归细节 | 64批未追平，转V7 | [v3-object-core-20261124](../../runs/v3-object-core-20261124) |
| 候选身份残差 V7 | 候选实体身份绕过候选深层解码后加回 | 完整512批；优于多项后续试验，整体仍低于修正V2 | [v3-candidate-identity-20261124](../../runs/v3-candidate-identity-20261124) |
| 属性记录MLP V8 | 键值和元数据绑定后共享MLP | 64批无优于V7的收益，未采用 | [v3-attribute-record-20261124](../../runs/v3-attribute-record-20261124) |
| V2场景融合 V9 | 在V8上靠拢V2全局融合 | 128批仍未追平；非纯融合与V7对照 | [v3-v2-scene-fusion-20261124](../../runs/v3-v2-scene-fusion-20261124) |
| 自适应候选融合 V10 | 按上下文学习身份残差强度 | 128批无确认收益，未采用 | [v3-adaptive-candidate-fusion-20261124](../../runs/v3-adaptive-candidate-fusion-20261124) |
| 所属实体条件细节 V11 | 按owner调整细节通道 | 128批未改善，未采用 | [v3-owner-detail-fusion-20261124](../../runs/v3-owner-detail-fusion-20261124) |
| 关系分组汇聚 V12 | 分组保留对象关系 | 128批无确认收益，未采用 | [v3-relation-object-pooling-20261124](../../runs/v3-relation-object-pooling-20261124) |
| 状态分离汇聚 V13 | 已知值和其他状态分开聚合 | 128批低于V7，未采用 | [v3-status-separated-pooling-20261125](../../runs/v3-status-separated-pooling-20261125) |
| 基础与细节联合融合 V14 | 增加共享联合残差 | 128批低于V7，未采用 | [v3-joint-object-fusion-20261125](../../runs/v3-joint-object-fusion-20261125) |
| owner条件字段汇聚 V15 | owner影响字段权重 | 128批摧毁率改善、三星及星数下降，未采用 | [v3-owner-field-pooling-20261125](../../runs/v3-owner-field-pooling-20261125) |
| 核心前端关系汇聚 V16 | 在V7前端单独加关系分组 | 仅准备和测试；未正式训练 | [v3-core-relation-pooling-20261125](../../runs/v3-core-relation-pooling-20261125) |
| V2补全控制JSON | 控制信息新增完整细节残差 | 原型已验证；不等于正式训练有效 | [v2-control-details-20261125](../../runs/v2-control-details-20261125) |
| V2补全原始属性 | 原始数值、未知/缺失状态残差；修正null路径 | 已训练变体未恢复V2效率 | [v2-raw-numeric-null-fix-20261125](../../runs/v2-raw-numeric-null-fix-20261125) |
| V2补细节＋身份残差 | V2细节前端再加候选身份 | 128批仍落后，未采用 | [v2-raw-candidate-residual-prototype-20261125](../../runs/v2-raw-candidate-residual-prototype-20261125) |
| V2补细节＋独立候选查询 | 候选各自读场景，不互相注意 | 128批无确认收益，未采用 | [v2-candidate-interaction-prototype-20261125](../../runs/v2-candidate-interaction-prototype-20261125) |
| V2候选签名残差 | 候选行投影后加签名 | 128批无确认收益，未采用 | [v2-signature-residual-prototype-20261125](../../runs/v2-signature-residual-prototype-20261125) |
| V2候选前缀树 | 共享候选祖先编码 | 128批无确认收益，未采用 | [v2-prefix-tree-prototype-20261125](../../runs/v2-prefix-tree-prototype-20261125) |
| V7候选前缀树 | 完整ObjectCore＋祖先前缀融合 | 完整512批；448单点较好，完整早晚曲线均更差，未采用 | [v3-object-prefix-fusion-20261125](../../runs/v3-object-prefix-fusion-20261125) |
| 融合归一化增益4 | 仅放大候选融合LayerNorm初值 | 256批低于V7与基线，未采用 | [v3-fusion-norm-gain-20261125](../../runs/v3-fusion-norm-gain-20261125) |
| 完整候选字段直达残差 | 解码后加回完整字段聚合 | 完整32/64/96/128曲线均值低于V7与修正V2；已保存128批权重后计划停止 | [v3-direct-token-residual-prototype-20261125](../../runs/v3-direct-token-residual-prototype-20261125) |
| 共享父节点＋叶子读场景 | 减少重复父查询，叶子再读场景 | 完整32/64/96/128曲线均值低于V7与修正V2；已保存128批权重后计划停止 | [v3-shared-parent-layout-probe-20261125](../../runs/v3-shared-parent-layout-probe-20261125) |
| V7独立候选查询 | 完整V7前端，去候选间注意 | 已完成128批评估并计划停止；整体未改善 | [v3-object-independent-query-prototype-20261125](../../runs/v3-object-independent-query-prototype-20261125) |
| 细节初始增益0.01 | 完整信息不删，原0.1改0.01可学习初值 | 仅离线与4局Native预检；按最新V2逐项加回方向暂缓，不正式启动 | [v3-detail-initial-scale-probe-20261125](../../runs/v3-detail-initial-scale-probe-20261125) |
| 历史初始化对照 | 恢复历史初始权重，隔离新增role造成的RNG变化 | 不足以解释性能差异 | [v2-initialization-control-20261125](../../runs/v2-initialization-control-20261125) |

## 输出、协议及工程改动

| 项目 | 变化及处置 |
|---|---|
| 输出头 | V2条件式输出→V3三个并行头；候选choice表示及位置头同时变化。仍是未单独拆清的差异；当前任务不改现有头。 |
| 初始化概率 | 现规则：选择候选初始等权；各自合法数量、位置条件内均匀；固定数量及无关头不影响概率。曾试过完整联合候选等权，已被用户后续决定取代。 |
| 位置分解 | 100×100＋256→50×50＋512，最终原生位置分辨率相同，参数化不同；不是空间输入网格大小。 |
| tick和wait | 曾用8tick方案；最终恢复普通动作1tick，wait数量N＝Ntick。历史优秀V2也是1tick。 |
| 数值精度 | BF16→局部FP32稳定性尝试→全FP32、TF32关闭；保留严格采样/回放一致性检查。 |
| 批次 | 256等实测未提速；当前逻辑256，四学习进程物理上限均32，推理32，不对称缩批已撤回。 |
| 递归复制/索引 | 节点存储、分层更新、避免整表复制、场景候选联合编码与共享定义复用；保留等价性检查，不能与架构收益混称。 |
| 缓存 | 定义/打包索引/位置编码/计数常量复用；避免命中后重复构造。详见优化审计目录。 |
| 垃圾回收 | 清理循环引用和回收开销；已有工程修复，不能解释为学习能力提高。 |
| worker原始输入预处理 | ABBA实测约1.3%差异属噪声，无确认收益，保持关闭。 |
| 优化器/训练设置 | 当前Adam，非AdamW；32局、4×8组、4轮PPO、奖励2×星数＋摧毁率/100、LR6e-5/骨干2e-5。 |
| 监控与存档 | 主监控指向V2编码＋当前V3协议对照；早期观察器序列化故障仅造成部分权重归档缺失，非训练失败，已修复并增加早期归档。 |
| 中断分类 | 计划停止、预算结束、Native脚本失效、OOM/数值异常分别记录；不将监控超时当训练停止。 |

## 必须保留的事实修正

| ID | 最终规则 |
|---|---|
| transport_alternatives | 有援军兵时，部署前可选择旗帜；携带器械不提前删除旗帜；自有和援赠器械均适用。 |
| transport_success_lock | 首次成功部署旗帜或器械后互斥锁定；失败不锁定，卸载或死亡不解锁；同批重复或互斥组合在执行层拒绝。 |
| transport_native_card | 选择运输方式调用原版7130，原版卡片同步；不额外推进战斗tick。 |
| castle_spells | 无援军兵不提供旗帜；援军法术独立，来源、库存、等级和容量分别校验。 |
| single_selected_siege | 遵守已约定的选配子集：自有和援赠器械合计最多选一台，mask与独立配兵校验一致。 |
| warden_alt_mode | 仅目录HasAltMode的英雄开放模式；当前常驻英雄为永王。自身首次成功部署前可切，其他部队已下场或正式计时不影响；自身部署后及召回后禁切。 |
| warden_native_mode | 使用原版7398命令JSON loader与getter，观测和原生配置一致；不是仅改avatar。 |
| draft_constraints | 英雄出战数、宠物唯一归属、装备兼容/互斥、本数解锁、超级兵类型上限和所有容量受约束；可提前开战，不强制填满或强制装备；战斗不更换阵容、宠物或装备。 |
| recall_native_members | 召回选择、容量、优先级和完成时机由原版执行；器械及未释放载兵不能召回，释放后的援军可召回；不是重写库存生成新兵。 传送门装备生成召回组和重部署同样走原版状态反馈。 |
| recall_container_identity | army/donated召回容器由法术来源决定，不等同成员原兵源；多组及同索引不同容器独立，组索引仅作执行引用。 |
| recall_state | 原对象重部署保留血量、技能使用/就绪、克隆寿命及效果；技能按原版就绪延迟开放；召回不恢复运输槽。 |
| recall_no_double_count | 召回组内成员从场上实体、网格、技能候选及运动估计排除；重部署恢复，清除旧位置防止虚假传送速度。 |
| recall_hand_input | 召回组及所有成员作为手牌和候选内容输入，含类型、等级、血量、技能等；不只输入临时ID；数量字段不适用。 |
| guardian_projection | 18本当前阵型守护者数组正确转换原生字段；实际激活布局slot0与源配置一致，等级和坐标不改写；未知等级不编造满级。 |
| building_modes | 建筑改装、武器模式、武器等级和超充配置绑定到对应实体及坐标；保持防守源配置。 |
| runtime_truth | HP区分已知/未知/不适用；法术、克隆、活动能力、减伤列表的运行时计时和状态来自已核验原版读取，保留单位；不以配置总时长伪造剩余寿命。 |
| visibility_and_targets | 隐藏陷阱/特斯拉不提前泄漏；触发后生命周期保留，重装不被历史触发覆盖；攻击目标为可见浅层关系，防环且实例ID不作神经数值特征。 |
| clone_owner | 镜像不被当成另一个装备/宠物本体，保留自己的动态效果；技能状态关联本体。 |
| registered_input_contract | 保留新增19个运行时属性和1个关系role，旧语义ID不重排；IPC/摘要/缓存包含动态变化，训练不复用旧计算图。 |
| execution_masks | 每个普通action后推进1原版tick，wait数量即tick数，终局按实际推进结束；数量、库存、容量、命令预算及部队/法术位置mask在采样前约束，无事后数量截断改动作概率；执行失败不按成功计分。 |
| precision_replay_saving | FP32且TF32关闭；保留严格概率回放检查、无效公共softmax bias冻结、失败批次保存、原子checkpoint和来源/注册表归档。 |
| physical32 | 逻辑回放窗口256，四张学习卡统一物理上限32，按原权重累积梯度；保留32场、4轮优化与原奖励。 |
| presentation | 原版动画时钟与结算推进修正保留；8766共享运输卡及两组召回2→1→0真实HUD验证。 |
| hero_revive | 复活法术按原版恢复原英雄；连续两次复活保留单个原对象，不生成额外英雄或重新开放普通英雄部署。 |

## 台账建立时的进程快照（后续状态见文末最新表）

以下仅为进度索引，判断优劣须看完整曲线。

| 对照 | 已完成批次 | 精确进程核验 | 最新验证批次/三星数 |
|---|---:|---|---|
| corrected_v2_reference | 1024 | budget_complete | 1024 / 52 |
| identity_control | 135 | interrupted | 128 / 11 |
| independent_queries | 128 | interrupted | 128 / 11 |
| signature_residual | 128 | interrupted | 128 / 4 |
| v2_input_current_heads_diagnostic | 128 | budget_complete | 128 / 8 |
| prefix_fusion | 133 | interrupted | 128 / 4 |
| object_prefix_fusion | 512 | budget_complete | 512 / 44 |
| fusion_norm4 | 258 | interrupted | 256 / 42 |
| direct_token_residual | 113 | 存活且命令匹配 | 96 / 4 |
| parent_scene | 98 | 存活且命令匹配 | 96 / 1 |
| v2_full_v3_protocol_control | 166 | 存活且命令匹配 | 160 / 22 |
| object_independent_queries | 70 | 存活且命令匹配 | 64 / 1 |

## 后续加回顺序

1. 固定完整修正规则V2作为主基线；所有事实修正直接保留。
2. 在编码/全局融合范围逐项补齐V3遗漏信息，先简单可学习残差，避免一次叠加多个模块。
3. 每轮记录唯一差异、输入覆盖、初始化、匹配训练/验证曲线；有实测收益才进入下一版。
4. 当前并行头、掩码和概率规则保持，完整V2的原头只作基线参照；若要改变输出设计，另行明确。
5. 本表未证明有用的架构模块不默认堆入最终版本；信息覆盖要求不因模块未采用而取消。

## 防遗漏索引

完整历史台账快照见 change-inventory-evidence.json，其中包含全部ledger条目、当前进程及24组规则原记录；旧条目中的“active”以本文实时核验覆盖。

| 审计目录 | 原始记录入口 |
|---|---|
| [v2-candidate-interaction-prototype-20261125](../../runs/v2-candidate-interaction-prototype-20261125) | benchmark.json, comparison-observer-launch.json, comparison-observer-startup-fixed-launch.json, comparison-observer-status.json, decoder-equivalence.json |
| [v2-complete-detail-prototype-20261125](../../runs/v2-complete-detail-prototype-20261125) | audit.json, benchmark.json, compact-cache-assessment.json, compact-cache-benchmark.json, compact-cache-verification.json |
| [v2-control-details-20261125](../../runs/v2-control-details-20261125) | audit.json, backward-compatibility.json, benchmark-reverse.json, benchmark.json, design.json |
| [v2-detail-influence-audit-20261125](../../runs/v2-detail-influence-audit-20261125) | action-target-state-path.json, decision-efficiency.json, hero-health-sensitivity.json, input-route-coverage.json, journal-comparison.json |
| [v2-encoder-full-v3-protocol-tick1-fp32-4096-fresh-20261125](../../runs/v2-encoder-full-v3-protocol-tick1-fp32-4096-fresh-20261125) | catalog.snapshot.json, evaluation-0.json, evaluation-128.json, evaluation-160.json, evaluation-32.json |
| [v2-encoding-restoration-20261125](../../runs/v2-encoding-restoration-20261125) | audit.json, backward-compatibility.json, benchmark.json, capture32-process-proof.json, comparison-observer-status.json |
| [v2-factual-corrections-20261125](../../runs/v2-factual-corrections-20261125) | architecture-preflight-proof.json, comparison-observer-launch.json, comparison-observer-status.json, correction-matrix.json, final-history-decision-audit.json |
| [v2-full-restoration-20261125](../../runs/v2-full-restoration-20261125) | audit.json, comparison-observer-launch.json, comparison-observer-status.json, first32-native-action-proof.json, first32-native-comparison.json |
| [v2-full-v3-protocol-control-20261125](../../runs/v2-full-v3-protocol-control-20261125) | comparison-observer-launch.json, comparison-observer-status.json, formal-first-update-proof.json, formal-initialization-proof.json, frozen-verification.json |
| [v2-initialization-control-20261125](../../runs/v2-initialization-control-20261125) | comparison-observer-launch.json, comparison-observer-repair-launch.json, comparison-observer-status.json, formal-initialization-proof.json, formal-training-proof.json |
| [v2-prefix-tree-prototype-20261125](../../runs/v2-prefix-tree-prototype-20261125) | comparison-observer-launch.json, comparison-observer-status.json, decoder-verification.json, formal-first-update-proof.json, formal-initialization-proof.json |
| [v2-raw-candidate-residual-prototype-20261125](../../runs/v2-raw-candidate-residual-prototype-20261125) | assessment.json, benchmark.json, comparison-observer-fixed-reference-launch.json, comparison-observer-launch.json, comparison-observer-resume-launch.json |
| [v2-raw-numeric-null-fix-20261125](../../runs/v2-raw-numeric-null-fix-20261125) | actor-benchmark.json, comparison-observer-launch.json, comparison-observer-status.json, failure-and-correction.json, formal-first-update-proof.json |
| [v2-raw-numeric-prototype-20261125](../../runs/v2-raw-numeric-prototype-20261125) | assessment.json, batch-cache-verification.json, benchmark-before-batch-cache.json, benchmark.json, capture32-process.json |
| [v2-raw-preparation-optimization-20261125](../../runs/v2-raw-preparation-optimization-20261125) | actor-benchmark.json, assessment.json, design.json, trained-equivalence.json, verification.json |
| [v2-rule-inflation-audit-20261125](../../runs/v2-rule-inflation-audit-20261125) | assessment.json, journal-transport-violations.json, reevaluation-full-episodes.json, reevaluation-launch.json, reevaluation-partial.json |
| [v2-signature-residual-prototype-20261125](../../runs/v2-signature-residual-prototype-20261125) | benchmark.json, comparison-observer-launch.json, comparison-observer-status.json, formal-first-update-proof.json, formal-initial-evaluation-proof.json |
| [v2-worker-input-prototype-20261125](../../runs/v2-worker-input-prototype-20261125) | actor-benchmark.json, assessment.json, native-throughput-assessment.json, native-throughput-current.json, native-throughput-launch.json |
| [v3-adaptive-candidate-fusion-20261124](../../runs/v3-adaptive-candidate-fusion-20261124) | audit.json, backward-compatibility.json, formal-first-update-proof.json, formal-initialization-proof.json, formal-native-start-proof.json |
| [v3-attribute-pooling-20261123](../../runs/v3-attribute-pooling-20261123) | baseline-recovered-update.json, benchmark-4-initial.json, benchmark.json, launch.json, previous-launch.json |
| [v3-attribute-record-20261124](../../runs/v3-attribute-record-20261124) | adopted.json, adoption-before-stop.json, adoption-stopped.json, audit.json, basic-detail-balance.json |
| [v3-batch256-audit-20261124](../../runs/v3-batch256-audit-20261124) | sweep.json |
| [v3-bf16-20261123](../../runs/v3-bf16-20261123) | bf16.json, fp32.json, inference.json, input-coverage-audit.json, launch-before.json |
| [v3-bf16-replay-fix-20261123](../../runs/v3-bf16-replay-fix-20261123) | diagnosis.json, failure-before.json, launch-before.json, report.json, resume.json |
| [v3-candidate-identity-20261124](../../runs/v3-candidate-identity-20261124) | activated.json, activation-process.json, audit.json, before-resume128-manifest.json, before-resume128-status.json |
| [v3-core-relation-pooling-20261125](../../runs/v3-core-relation-pooling-20261125) | audit.json, backward-compatibility.json, benchmark-reverse.json, benchmark.json, design.json |
| [v3-correctness-followup-20261124](../../runs/v3-correctness-followup-20261124) | frontend_audit.json, index_select_saved_state.json, normalization-audit.json, replay-16-32-64.json |
| [v3-detail-initial-scale-probe-20261125](../../runs/v3-detail-initial-scale-probe-20261125) | formal-launch-preparation.json, frozen-verification.json, native-preflight-proof.json, native-smoke-launch.json, production-integration.json |
| [v3-direct-token-residual-prototype-20261125](../../runs/v3-direct-token-residual-prototype-20261125) | comparison-observer-launch.json, comparison-observer-status.json, default-equivalence.json, factual-retention-proof.json, field-gradient-connectivity.json |
| [v3-efficiency-growth-audit-20261124](../../runs/v3-efficiency-growth-audit-20261124) | component-prepared.json, component-profile-v2.json, component-profile.json, episode-growth.json, summary.json |
| [v3-entity-global3-no-grid-20261124](../../runs/v3-entity-global3-no-grid-20261124) | activated.json, audit.json, before-manifest.json, before-pointer.json, before-stop.json |
| [v3-entity-speed-diagnosis-20261124](../../runs/v3-entity-speed-diagnosis-20261124) | profile.json |
| [v3-evaluation-archive-20261125](../../runs/v3-evaluation-archive-20261125) | launch-failed-interpreter.json, launch.json, status.json |
| [v3-flat-candidates-20261124](../../runs/v3-flat-candidates-20261124) | audit.json, choice-factory-checks.json, coordinate-review.json, launch-proposal.json, launched.json |
| [v3-fp32-tick1-fresh-restart-20261124](../../runs/v3-fp32-tick1-fresh-restart-20261124) | activated.json, audit.json, before-stop.json, initial-audit.json, launch-proposal.json |
| [v3-fresh-fp32-speed-audit-20261124](../../runs/v3-fresh-fp32-speed-audit-20261124) | activated.json, audit.json, before-manifest.json, before-monitor.json, before-pointer.json |
| [v3-fusion-norm-gain-20261125](../../runs/v3-fusion-norm-gain-20261125) | comparison-observer-launch.json, comparison-observer-recovery-launch.json, comparison-observer-status.json, formal-first-update-proof.json, formal-initialization-proof.json |
| [v3-fusion-scale-probe-20261125](../../runs/v3-fusion-scale-probe-20261125) | results.json |
| [v3-garbage-cycle-fix-20261124](../../runs/v3-garbage-cycle-fix-20261124) | activated.json, audit.json, before-maintenance.json, before-manifest.json, before-monitor.json |
| [v3-global3-no-branch-interaction-20261124](../../runs/v3-global3-no-branch-interaction-20261124) | activated.json, audit.json, before-manifest.json, before-pointer.json, before-stop.json |
| [v3-interruption-audit-20261124](../../runs/v3-interruption-audit-20261124) | current-manifest.json, current-probe.json, current-probe.selected.json, current-status.json, facts.json |
| [v3-joint-object-fusion-20261125](../../runs/v3-joint-object-fusion-20261125) | audit.json, backward-compatibility.json, benchmark.json, design.json, formal-first-update-proof.json |
| [v3-learning-goal-20261124](../../runs/v3-learning-goal-20261124) | activated.json, activation-process.json, aggregation-path-audit.json, architecture-comparison.json, before-pointer.json |
| [v3-light-performance-fix-20261123](../../runs/v3-light-performance-fix-20261123) | attention-precision.json, baseline.json, clean-after.json, clean-amp.json, clean-before.json |
| [v3-linear-wait-tick1-20261124](../../runs/v3-linear-wait-tick1-20261124) | activated.json, actor-audit.json, audit.json, before-evaluation-latest.json, before-failure.json |
| [v3-live-rule-audit-20261125](../../runs/v3-live-rule-audit-20261125) | four-current-initial-results.json, recent-results.json, results.json |
| [v3-microbatch32-restore-20261123](../../runs/v3-microbatch32-restore-20261123) | before-launch.json, before-status.json, checkpoint.json, first-update.json, interruption.json |
| [v3-object-core-20261124](../../runs/v3-object-core-20261124) | activated.json, all-status-smoke-process.json, audit.json, backward-compatibility.json, before-stop.json |
| [v3-object-independent-query-prototype-20261125](../../runs/v3-object-independent-query-prototype-20261125) | comparison-observer-launch.json, comparison-observer-status.json, early-archive-launch.json, factual-source-retention.json, formal-first-update-proof.json |
| [v3-object-prefix-fusion-20261125](../../runs/v3-object-prefix-fusion-20261125) | comparison-observer-launch.json, comparison-observer-recovery-launch.json, comparison-observer-status.json, formal-first-update-proof.json, formal-initialization-proof.json |
| [v3-oom-recovery-20261123](../../runs/v3-oom-recovery-20261123) | failure.json, gpu-smoke-typed-weighted.json, gpu-smoke.json, resume.json, status.json |
| [v3-optimization-coverage-20261124](../../runs/v3-optimization-coverage-20261124) | audit.json |
| [v3-optimization-retention-20261123](../../runs/v3-optimization-retention-20261123) | baseline.json, execution-comparison.json, launch-after.json, launch-before.json, physical-window-benchmark.json |
| [v3-owner-detail-fusion-20261124](../../runs/v3-owner-detail-fusion-20261124) | audit.json, backward-compatibility.json, formal-first-update-proof.json, formal-initialization-proof.json, formal-native-start-proof.json |
| [v3-owner-field-pooling-20261125](../../runs/v3-owner-field-pooling-20261125) | audit.json, backward-compatibility.json, benchmark.json, design.json, formal-first-update-proof.json |
| [v3-parallel-heads-20261124](../../runs/v3-parallel-heads-20261124) | alternate-warm-48gb.json, audit.json, before-grouped-sampling-launch.json, benchmark-48gb.json, benchmark.json |
| [v3-recall-encoding-example-20261124](../../runs/v3-recall-encoding-example-20261124) | input-complete.json, vectors.json |
| [v3-relation-object-pooling-20261124](../../runs/v3-relation-object-pooling-20261124) | audit.json, backward-compatibility.json, benchmark.json, formal-first-update-proof.json, formal-initial-native-proof.json |
| [v3-remaining-cost-audit-20261124](../../runs/v3-remaining-cost-audit-20261124) | architecture-learning-comparison.json, profile.json, spatial-padding.json |
| [v3-replay-consistency-recovery-20261124](../../runs/v3-replay-consistency-recovery-20261124) | archived-live-failure.json, audit.json, capture.json, choice-stage-divergence.json, choice-top-decomposition.json |
| [v3-scene-assembly-equivalence-20261124](../../runs/v3-scene-assembly-equivalence-20261124) | active-run-before.json, before-resume-launch.json, before-resume-manifest.json, gpu-audit.json, index_select_cpu_audit.json |
| [v3-selective-precision-20261124](../../runs/v3-selective-precision-20261124) | benchmark32.json, cpu-correctness.json, full-accumulation.json, precision-probe.json, prepared.json |
| [v3-semantic-compact-20261124](../../runs/v3-semantic-compact-20261124) | active-control-compatibility.json, audit.json, candidate-benchmark.json, candidate-scene-benchmark.json, compiler-fastpath-equivalence.json |
| [v3-shared-frontend-20261124](../../runs/v3-shared-frontend-20261124) | benchmark.json, gpu-smoke.json, launch-contract.json, launch.json, plan.json |
| [v3-shared-parent-layout-probe-20261125](../../runs/v3-shared-parent-layout-probe-20261125) | comparison-observer-launch.json, comparison-observer-status.json, cpu-timing.json, default-equivalence.json, factual-source-retention.json |
| [v3-spatial10-audit-20261123](../../runs/v3-spatial10-audit-20261123) | benchmark.json, launch-before.json, report.json |
| [v3-status-separated-pooling-20261125](../../runs/v3-status-separated-pooling-20261125) | audit.json, backward-compatibility.json, benchmark.json, design.json, formal-first-update-proof.json |
| [v3-tick1-direct-wait-20261124](../../runs/v3-tick1-direct-wait-20261124) | quantity_bench.json |
| [v3-uniform-head-init-20261124](../../runs/v3-uniform-head-init-20261124) | activated.json, audit.json, before-stop.json, independent-review.json, launch-proposal.json |
| [v3-v2-learning-audit-20261124](../../runs/v3-v2-learning-audit-20261124) | architecture.json, curves.json |
| [v3-v2-scene-fusion-20261124](../../runs/v3-v2-scene-fusion-20261124) | audit.json, backward-compatibility.json, deferred-for-v7-late-run.json, formal-first-update-proof.json, formal-initialization-proof.json |

逐项加回的隔离计划： [v2-incremental-addback-plan.json](v2-incremental-addback-plan.json)。尚未启动的V7细节增益试验暂缓，避免继续偏离V2起点。

新增独立准备项：`v2-control-only-addback-20261125`。与当前V2前端对照使用同一冻结源码，仅开启完整控制上下文残差；187个共有初始张量完全一致，新增26720参数，全部输出协议字段相同。尚未启动正式训练，不计作有效结果。

更新：完整候选字段直达残差32/64/96/128曲线平均三星率6.25%，低于原V7 13.28125%与完整修正V2 23.046875%；已在128批保存后计划停止。单项控制信息加回版本已从零正式启动（PID518896），初始参数验证通过，尚无训练效果结论。

单项加回首个32批验证：平均星数1.265625／三星2/64／摧毁65.609375%，同协议V2前端对照为1.203125／1/64／66%；只记录混合早期结果，不作整体优胜判断。

新增准备项 `v2-raw-only-addback-20261125`：只扩展原数值输入（+96参数），不带control/identity；此前raw正式试验均带control，故这是独立拆分。仅准备，尚未正式训练；属于数值重参数化，不声称新增信息或学习收益。

更新：共享父节点方案完整32/64/96/128曲线平均三星3.125%，低于V7 13.28125%及修正V2 23.046875%，已保存128批后计划停止。`v2-raw-only-addback-20261125`已从零正式启动（PID534524），初始参数核验通过；独立于控制信息分支，无训练收益结论。

更新：独立候选查询完整早期四节点平均星数1.53515625、三星8.984375%，未优于V7 1.5703125／13.28125%，已保存128批权重后计划结束；数值单项首32批星数与三星同基线、摧毁低0.9375个百分点，继续独立后续曲线，不合并。

新增准备项 `v2-identity-only-fusion-20261125`：纯V2编码＋单独候选身份直连（+1408参数），不带raw/control；此前V2身份直连正式试验同时含这两个分支，因此未隔离效果。187共有初始张量一致，输出协议不变，尚未正式训练。

身份直连单项已通过4局Native预检及32条更新后回放（最大LP误差2.384e-7），从零正式启动PID549689；191个初始张量与预检初始权重一致，尚无学习效果结论。

## 最新独立试验状态

更新时间：2026-11-25T22:28:49.284907+08:00

| 试验 | 已完成批次 | 实际状态 | 最新验证 | 证据 |
|---|---:|---|---|---|
| V2编码＋当前协议基线 | 276 | sampling，精确进程存活 | 256批：星数2.1406，三星27/64 | [v2-full-v3-protocol-control-20261125](../../runs/v2-full-v3-protocol-control-20261125) |
| 仅补完整控制信息 | 99 | sampling，精确进程存活 | 96批：星数1.5781，三星6/64 | [v2-control-only-addback-20261125](../../runs/v2-control-only-addback-20261125) |
| 仅数值表示扩展（+96） | 52 | sampling，精确进程存活 | 32批：星数1.2031，三星1/64 | [v2-raw-only-addback-20261125](../../runs/v2-raw-only-addback-20261125) |
| 仅候选身份直连（+1408） | 14 | sampling，精确进程存活 | 0批：星数0.5312，三星1/64 | [v2-identity-only-fusion-20261125](../../runs/v2-identity-only-fusion-20261125) |

以上是进度索引，不是最佳单点排名。控制信息截至32/64/96曲线无持续改善；数值、身份直连仍等待完整早期曲线。全部当前输出头、掩码和概率规则保持。

控制信息单项完整32/64/96/128评估：星数1.5625、摧毁77.6875%、三星13.28125%，同头基线1.54296875／77.1953125%／11.328125%；三项温和改善，保留原试验不变继续至256复核，不叠加其他模块；仍未追平完整修正V2。

数值单项截至32/64/96三验证节点的完整已观测曲线三项均优于同头V2前端基线和原V7，尚未追平修正完整V2。保留该+96参数方案继续128及中后期评估，不自动合并旧control+raw弱组合。

## 数值表示独立试验128批最终早期结论

已完成32/64/96/128全部固定64验证。相对同头V2对照，曲线均值差为星数−0.00390625、摧毁率−0.30859375个百分点、三星率＋0.390625个百分点，整体基本持平。按用户“无收益舍弃”的方向，不进入最终增量；保存128检查点及完整评估后计划停止，精确进程已退出，状态为 interrupted/KeyboardInterrupt（主动SIGINT，不是训练故障）。后期上限未测试。证据：`runs/v2-raw-only-addback-20261125/validation128-curve-assessment.json`、`stopped-after128.json`。

## 身份融合独立试验128批结论

完整32/64/96/128曲线相对同头V2：平均星数−0.14453125，摧毁率−5.1640625个百分点，三星率−5.859375个百分点。舍弃此融合残差，保留128检查点和证据后主动停止，已确认进程退出；后期未测。证据：`runs/v2-identity-only-fusion-20261125/validation128-curve-assessment.json`、`stopped-after128.json`。

## 候选行投影简化独立试验

仅将候选聚合后的额外MLP替换成直接向量通路＋零初始化计数映射，保留同一V2字段编码、decoder、输出头和概率规则。参数2,542,627；183个公共初始张量精确一致。真实输入契约与非均匀回放检查通过，Native四局290决策四更新回放误差0、OOM0。正式从零512批已启动，128批复核，不叠加control/raw/identity。此试验仍是融合诊断，不等于已完成V3全部泛化信息覆盖。证据：`runs/v2-direct-row-fusion-prototype-20261126/parallel-trial.json`。

## 控制信息补充完整512批结论

已自然完成512批/2048更新。全部16个32～512验证点对同头V2：星数＋0.2080078125，摧毁率＋2.14453125个百分点，三星率＋13.37890625个百分点。后期256～512九点平均三星率：同头V2 50.520833%，控制补充71.354167%，完整修正V2 81.076389%。早期控制补充13.28125%仍低于完整修正V2 23.046875%。保留为有益增量，未达到总目标；不自动叠加已失败raw或identity。证据：`runs/v2-full-v3-protocol-control-20261125/validation512-curve-assessment.json`、`runs/v2-control-only-addback-20261125/validation512-curve-assessment.json`。

## 候选汇聚简化独立试验128批结论

四点平均1.50390625星、75.70703125%摧毁率、7.421875%三星；相对同头对照分别−0.0390625星、−1.48828125个百分点、−3.90625个百分点。按完整早期窗口舍弃，保存validation128.pt与评估证据，后期未测。

## 候选MLP输入直连独立试验

保留原候选MLP，在decoder前加汇聚字段向量直连；不改输出头、不叠加控制/数值/身份增量，参数仍2,608,675。187个初始张量与同头基线精确一致，Native4局290决策4更新回放误差0、OOM0。正式从零512批预算，128批首次取舍。审计目录：`runs/v2-row-mlp-residual-prototype-20261126`。与已舍弃的去MLP、decoder后残差分开记录。


## 候选字段分别融合原型（2026-11-26，尚未正式训练）

在修正V2前端＋当前输出头对照上，候选八类字段按现有FIELDS ID分别汇总，再通过原候选MLP融合；扩展首层线性，增加229,376参数。每个字段块初始复制原映射，其余186个初始状态张量逐项完全一致，输出头、掩码和概率规则不改。41份真实输入878个候选字段路由通过；8份非均匀输出等价误差1.19e-7、采样回放误差0；合成输入覆盖装备/宠物等全部8字段梯度。隔离版本manifest及全部参数恢复精确。仅证明原型与构建正确，未证明训练收益；待Native预检。证据：`runs/v2-field-separated-row-prototype-20261126/`。


### 字段分别融合正式对照已启动

原生4局290决策4次更新完成，回放误差0、OOM0。正式从零对照已启动：初始64场逐场星数/摧毁率与同头基线一致；首批32局1638决策、4次更新完成，四学习进程批量均32，回放误差0、OOM0。训练设置及当前头/概率/wait规则一致性断言通过；128批先判定。尚无正式训练验证收益结论。


### 候选MLP输入直连128批结论

完整32/64/96/128批固定64阵型曲线均值：1.5078125星、72.03515625%摧毁率、8.59375%三星率；相对同头基线分别-0.03515625星、-5.16015625个百分点、-2.734375个百分点，三项均未改善。128批实际权重版本/SHA已核验归档，计划SIGINT停止，进程退出已确认。舍弃，不叠加到后续方案；后期未测。证据：`runs/v2-row-mlp-residual-prototype-20261126/validation128-curve-assessment.json`、`planned-stop-after128.json`、`stopped-after128.json`。


### 候选字段分别融合128批结论

完整32/64/96/128批固定64阵型曲线均值：1.44140625星、74.4375%摧毁率、7.8125%三星率；相对同头基线分别-0.1015625星、-2.7578125个百分点、-3.515625个百分点，三项均未改善。64批局部回升没有持续。128批实际权重版本/SHA核验归档后计划SIGINT停止，进程退出已确认。舍弃，不叠加后续方案；后期未测。证据：`runs/v2-field-separated-row-prototype-20261126/validation128-curve-assessment.json`、`planned-stop-after128.json`、`stopped-after128.json`。

### 候选融合深度单变量对照（2026-11-26）

隔离运行时 `runs/v2-one-layer-candidate-fusion-20261126`：候选decoder 2→1，保留三层全局融合及原输入、当前输出头与概率。构造完整模型后移除第二层，确保169个共同初始张量逐项一致。参数2,608,675→2,344,099，manifest严格恢复及8份真实输入初始三个头输出相等检查通过。Native预检已启动；尚无训练质量结论。

候选单层对照Native预检完成：4局290决策、4次更新，初始回放误差0、OOM重试0。正式从零训练已启动，PID794411，32 workers / 4 groups / 4 learners，每卡物理微批32；首个判断窗口32/64/96/128，完整预算512批，验证与权重归档观察进程已启动。尚无收益结论。

候选单层融合训练后回放检查：实际第2批权重严格恢复，8份真实输入的单条采样与批量回放log概率最大误差0，反向梯度有限、输入未修改。权重SHA及检查脚本保存在 `runs/v2-one-layer-candidate-fusion-20261126/early-trained-replay-proof.json`；该检查不代表训练收益或全输入覆盖证明。

候选单层融合首个验证32批：64阵型平均1.296875星、65.21875%摧毁、1个三星；同头原深度为1.203125星、66%摧毁、1个三星。仅首点，不作保留或舍弃结论。32权重SHA及同批对照见 `runs/v2-one-layer-candidate-fusion-20261126/validation32-summary.json`；完整32/64/96/128窗口仍在运行。长程同头对照已验证832批：34/64三星；26个匹配验证点平均44.8317%，完整修正V2同阶段72.1755%，仍未追平。

候选单层融合64批验证：1.265625星、69.671875%摧毁、2/64三星。32/64两点平均相对同头对照+0.046875星、-0.1640625摧毁百分点、三星相同；相对完整修正V2仍落后。完整四点窗口未完成，不据两点保留/舍弃。权重版本64及SHA已存 `runs/v2-one-layer-candidate-fusion-20261126/validation64-summary.json`，曲线已刷新。

候选单层融合96批验证：1.390625星、72.9375%摧毁、2/64三星。32/64/96三点均值相对同头对照-0.0625星、-3.4791667摧毁百分点、-2.0833333三星百分点；减少候选层数暂未带来收益。权重SHA及同批完整比较见 `runs/v2-one-layer-candidate-fusion-20261126/validation96-summary.json`。继续到原定128批完整窗口再取舍。

### 场景条件化候选字段加权离线原型（2026-11-26）

`runs/v2-scene-conditioned-field-pooling-20261126/probe.py`：scene经零初始化128×128查询映射，与已有字段向量打分；在同一候选内部归一化后汇总，不删除字段，进入原候选MLP及两层decoder。新增16,384参数，均匀初始时与原汇总等价。8份真实输入初始三个头输出、非均匀头输出与原实现精确一致，单条/批量回放误差0；反向梯度有限且scene查询非零；合成8字段输入梯度及排列检查通过。仅离线hook原型，尚未接入正式模型/manifest、未做Native预检、未启动训练，无速度或质量结论。当前单层融合实验不变。

场景条件化字段加权已接入隔离运行时，manifest及严格参数恢复通过；187个共同初始张量与基线完全一致，新增查询权重为零。8份真实输入初始及非均匀头输出精确等价。Native 4局/4次更新预检已启动PID827887；正式实验未启动，等待当前候选单层128批决策。证据 `runs/v2-scene-conditioned-field-pooling-20261126/preparation.json`。

场景条件化字段加权Native预检正常预算完成：4局、290决策、4次更新，初始回放误差0、OOM重试0；新增scene查询从零权重更新为有限非零值。权重SHA及更新记录见 `runs/v2-scene-conditioned-field-pooling-20261126/native-preflight-proof.json`。正式训练未启动，仍等当前单层128批决策。

候选单层融合完整128批窗口已完成并舍弃：32/64/96/128四点平均1.375星、71.92578125%摧毁、3.90625%三星，相对同头两层基线-0.16796875星、-5.26953125摧毁百分点、-7.421875三星百分点，三项均退化。128权重实际版本及SHA已核对，按计划SIGINT停止并确认退出；不是数值故障。后期未测，不自动叠加到后续实验。证据 `runs/v2-one-layer-candidate-fusion-20261126/validation128-curve-assessment.json`、`validation128-checkpoint-proof.json`、`stopped-after128.json`。

场景条件字段加权正式从零训练已启动PID838136：2,625,059参数，原187共同初始张量精确一致，新16,384查询参数初始零；保留原两层候选与三层全局融合，现有头/掩码/概率不变。32 workers/4 learners，每卡微批32；初评窗口128批、完整预算512批。旧单层融合已按负向完整曲线舍弃，不叠加。验证与归档进程已启动，尚无训练收益结论。

场景条件字段加权正式第3批实际权重检查：严格恢复，两层候选融合保留；scene查询已学习到非零权重（max0.0006159018），8份真实输入的单条采样与批量回放log概率最大误差0，scene查询反向梯度有限非零，输入未修改。证据 `runs/v2-scene-conditioned-field-pooling-20261126/early-trained-replay-proof.json`。不代表训练质量或全V3信息覆盖证明。

场景条件字段加权32批首个验证：1.109375星、64.265625%摧毁、2/64三星；同头基线1.203125星、66%摧毁、1/64三星。仅首点，无明确改善，不作保留/舍弃结论；完整128窗口继续。实际32权重版本、SHA及同批对照见 `runs/v2-scene-conditioned-field-pooling-20261126/validation32-summary.json`。

### 2026-11-26整机重启中断及恢复

系统boot journal确认上一启动记录于10:22左右终止，新boot10:26:55；重启具体触发原因未明，检查的旧boot末段未见OOM/GPU/panic/正常关机匹配记录，不据此断言根因。字段加权停于33批/132更新，长程同头对照981批/3924更新，旧进程及观察器均已消失。两份latest检查点已另存且校验版本、SHA、Adam状态、Python/Torch/CUDA RNG、模型manifest（仅JSON tuple/list序列化规范化）及原冻结源文件SHA。分别从33、981接续，保留原run和512/1024预算，原launch和manifest另存pre-reboot记录。恢复后第34/982批更新计数正确、微批32×4、OOM0，初始回放误差分别3.8147e-6/2.2888e-5。观察归档恢复，原监控数据发布器及主指针已更新，保留原训练起始时钟；中断期间墙钟耗时不作架构速度依据。证据 `reboot-interruption-20261126.json` 及各audit的 `reboot-recovery-preparation.json`、`reboot-resume-first-update-proof.json`。

### 有益control信息补充的长程续跑准备

`runs/v2-control-long-continuation-20261126`：原独立control-only补充晚期256..512验证平均三星率71.3542%，同头基线50.5208%、完整修正V2为81.0764%。准备将原seed17从零实验从512续至1024批，补齐长程表现；实际512权重SHA、Adam/RNG、原冻结源码已核验，不改架构/输出/概率。仅原optimizer预算2048→4096及resume参数变化。尚未启动，依赖当前长程主对照完成原1024预算并退出、1024验证权重归档；不与字段加权模块叠加。

### 长程同头对照完成与控制信息增量续跑
同头V2编码主对照完成1024批/4096次更新；768—1024九点平均验证三星率57.4653%，修正完整V2为85.9375%。不满足目标。证据：`../v2-full-v3-protocol-control-20261125/validation1024-curve-assessment.json`。有益控制信息增量从原512批检查点恢复模型、Adam及随机状态，延长到1024批；非新从零重复，输入/头/掩码/概率均不改。启动与监控归档：`../v2-control-long-continuation-20261126/launch.json`。字段加权版继续独立运行，第64批结果已归档，等待完整早期窗口。

### 场景条件字段加权：完整早期窗口舍弃
32/64/96/128四点平均：1.34765625星、70.30859375%摧毁、5.46875%三星；相对同头未加权版分别低0.1953125星、6.88671875个百分点、5.859375个百分点。128检查点SHA `dc22907674d752cff80701eb7c6a5fcb409dbc1b7cb31656b15a49eef1eb1e05`，全部同序64阵型比较已归档。已按计划SIGINT并确认退出；非数值故障，不推断未测试的后期上限。完整控制信息增量继续1024批长程观察。


### control补充长程结论与小幅初始化单变量对照（2026-11-26）

原control-only正常完成1024批，早期32—128四点平均三星13.28125%（完整修正V2为23.046875%），后期768—1024九点82.46528%（V2为85.9375%）；保留有益输入增量，尚未达到目标。证据 `runs/v2-control-only-addback-20261125/validation1024-curve-assessment.json`。

新隔离实验 `runs/v2-control-small-init-20261126` 只将control投影零初始化改为Normal(0,0.01/sqrt32)，固定fork RNG seed17001；所有其余初始张量精确一致，参数2,635,395不变，输出头/掩码/概率及完整control输入不变。实际初始64阵型记录逐条相等，8份非均匀头输出回放误差0。Native预检4局290决策4更新、误差0/OOM0；正式seed17从零PID92735，32 workers/4 learners/微批32。首点32批为1.3125星、66%摧毁、1/64三星，原零初始化为1.265625星、65.609375%、2/64三星；首点不作保留判断，等待完整128窗口。全部权重与验证由独立进程归档。


### control小幅非零初始化128批结论

完整32/64/96/128四点平均1.5859375星、77.046875%摧毁、11.71875%三星；原零初始化control为1.5625星、77.6875%、13.28125%。星数+0.0234375但摧毁−0.640625百分点、三星−1.5625百分点，无实际增益，舍弃初始化改动。128实际权重版本/步数/SHA已归档，按计划SIGINT并确认退出，非数值错误，后期未测。证据 `runs/v2-control-small-init-20261126/validation128-curve-assessment.json`、`stopped-after128.json`。


### 完整control独立token融合单变量对照（2026-11-26）

隔离运行时 `runs/v2-control-token-fusion-20261126` 将完整control JSON编码投影由加到scene改为额外独立token，保留原scene、全部typed实体/资源/候选和三层全局融合；参数2,635,395及213个初始状态张量与原control-only完全一致，manifest记录融合差异。当前输出头/掩码/概率不变，实际初始64阵型逐条完全相同。Native预检4局290决策4更新，回放误差0/OOM0，训练后8真实输入回放误差0、有限反向。正式seed17从零PID127682，首批32局1638决策4更新、误差0/OOM0；训练及权重归档进程已确认。先比较32/64/96/128完整早期窗口，尚无学习收益证据。

### Independent control token: final early-window decision

Seed17 fresh0, validation32/64/96/128 mean:1.296875 stars,70.8125% damage,3.125% triples. Original control residual:1.5625/77.6875%/13.28125%; corrected complete V2:1.84765625/82.41796875%/23.046875%. Discard. All128 checkpoint and64-layout comparisons archived. Planned SIGINT after assessment; process confirmed terminal at129 batches/516steps, no numerical failure. Evidence:runs/v2-control-token-fusion-20261126/validation128-curve-assessment.json and stopped-after128.json.

### Control-only baseline with independent candidate queries

Fresh seed17 trial runs/v2-control-independent-candidates-20261126, trainer164793. Only existing independent-candidate-queries flag added to retained original additive control-only baseline; original frozen runtime copied unchanged.2,635,395 parameters,213 initial state tensors exact and64 initial Native evaluations byte-equivalent as JSON records. Native4episodes/290decisions/4updates replay0/OOM0; postupdate8-real-input replay0 finite backward. Current heads/probabilities/masks preserved. Compare32/64/96/128 before retention.


### Independent candidate queries: early-window decision

Discarded after fixed64 validation at batches32/64/96/128. Mean stars1.38671875, damage72.53515625%, three-star rate6.640625%; original control-only1.5625/77.6875%/13.28125%, corrected whole V2 1.84765625/82.41796875%/23.046875%. Current128:1.46875 stars,75.75% damage,3/64 three stars. Checkpoint and assessment archived in `runs/v2-control-independent-candidates-20261126`. Planned exact-owner SIGINT sent; no numerical failure or late-performance conclusion.


### Control encoder width128 trial

Frozen original control-only runtime; only control encoder width32→128, feedforward64→256 and zero output projection128→128. Original additive scene integration/global3/candidate interactions/current heads unchanged. Parameters2,874,915. Seed17 fresh0 formal PID208221. Native4episodes290decisions4updates replay0 OOM0; trained replay1.9073486328125e-6, finite gradients. Quality pending. Audit: `runs/v2-control-width128-20261126`.


### User-directed complete corrected V2 restoration

User explicitly chose original corrected V2 heads. Primary anchor is the complete corrected V2 1024-batch run and frozen runtime, not V2 frontend plus V3 heads. Width128 trial stopped for route change after only32 validation; no complete early-window rejection. Monitor points to completed corrected V2 anchor. No new training launched in this restoration step. V3 extra input coverage remains an incremental migration requirement, not already satisfied by V2. Evidence: `runs/v2-mainline-restoration-20261126/restoration.json`.


### Complete corrected V2 + control context prototype

Independent frozen corrected V2 runtime, original autoregressive heads/initialization/exploration and thread learners retained. Added32D complete control JSON encoder with zero32→128 scene residual. Parameters2,470,787 (+26,720). Original187 initial tensors exact; eight battle observations initial actions/logprobs exact, replay0 and finite backward; strict manifest restore. Native preflight PID217759; no formal quality run yet. Width128 V3-head trial stopped at37 batches by explicit user route change, not a full-window negative result.


### Legacy control addback complete early window

32/64 exactly match anchor,96 improves,128 below anchor. Four-point means: {"current": {"mean_stars": 1.85546875, "mean_damage": 82.7265625, "three_star_rate": 0.22265625}, "current_corrected_v2_network": {"mean_stars": 1.84765625, "mean_damage": 82.41796875, "three_star_rate": 0.23046875}} . Early result approximately flat; continue unchanged to late-window assessment, not promoted as superior. Evidence: `runs/v2-legacy-control-addback-20261126/validation128-curve-assessment.json`.


### Legacy control addback: mid-window through480

Same ordered64 validation layouts, seed17 fresh0, complete corrected V2 original heads plus only additive complete control context. Across batches256/288/320/352/384/416/448/480, current mean stars2.857421875, damage98.150390625%, triples86.71875%; corrected V2 at the same versions2.7890625/97.48828125%/81.0546875%. Triples improve5.6640625 percentage points over eight consecutive validation points. Latest480:59/64 versus56/64. Early32..128 approximately flat as recorded above. Continue the unchanged1024-batch budget; full256..512 and768..1024 windows remain incomplete. This is positive mid-window evidence, not exhaustive V3 information parity or a completed goal. Source: `runs/v2-legacy-control-addback-20261126/validation480-curve-assessment.json`; plots: `validation-curves.png`, `training-curves.png` in the same audit directory.


### Legacy control addback: complete256..512 window

Same fixed64 layouts, fresh seed17. All nine validation points256..512: current2.8506944444 stars/98.0694444444% damage/86.1111111111% triples versus complete corrected V2 2.7916666667/97.5121527778%/81.0763888889%. Triples +5.0347222222 percentage points. Latest512 ties52/64 triples. Early32..128 approximately flat. Exact512 checkpoint SHA verified against early-capture provenance, version512/2048 steps. Continue unchanged to1024; late window and full V3 input parity remain incomplete. Evidence: `runs/v2-legacy-control-addback-20261126/validation512-curve-assessment.json`.


### 2026-11-27: corrected-V2 incremental experiments

| Increment | Early validation mean stars / three-star | Middle three-star | Late three-star | Decision |
|---|---|---|---|---|
| Complete corrected V2 anchor, original heads | 1.84765625 / 23.046875% | 81.076389% | 85.9375% | Mainline anchor |
| Full control JSON32D zero residual, original heads | 1.85546875 / 22.265625% | 86.111111% | 84.895833% | Early/late near anchor, middle better; not higher ceiling |
| Add learned scalar field weighting129 parameters | 1.76171875 / 22.265625% | Not run | Not run | Discard after complete128 early gate |
| Add identity-initialized fourth global fusion layer198272 parameters | 1.51953125 / 12.5% | Not run | Not run | Discard after complete128 early gate |

Evidence: v2-legacy-control-addback-20261126/completed-curve-assessment.json; v2-legacy-field-weights-20261127/early-gate-assessment.json; v2-legacy-fusion4-identity-20261127/early-gate-assessment.json. All fresh seed17 with same fixed64 validation and factual protocol. Three-layer original fusion and original attribute aggregation retained.

Diagnostic correction: late validation samples actions with a fixed per-layout RNG seed, not greedy. On layout79247b2ce63d89ed2aebc1c4, eight action seeds gave4/8 three-star at768 and3/8 at896, reversing the single-seed ranking. Greedy896 repeated wait1 for209 of256 logged decisions; bounded diagnostic is not a completed battle outcome. Do not infer forgetting or insufficient capacity solely from cross-checkpoint single outcomes.


### Numeric3 residual completed1024 (2026-11-28)

96-parameter zero residual from exact V3 three numeric features: early22.65625% vs correctedV2 23.046875%; middle81.944444% vs81.076389%; late82.986111% vs85.9375%. Full fresh4096 optimizer steps completed, no OOM, max replay8.5831e-6, final checkpoint SHA verified. Discard as improvement: no late gain and higher observed runtime. Evidence: v2-legacy-numeric3-residual-20261127/completed-curve-assessment.json.


### 2026-11-28: full-curve review and second-seed paired replication

Full-curve review: corrected V2 + complete control context is approximately tied early/late and improves the seed17 middle window by5.034722pp; saying every increment failed to match V2 is too broad. It has not demonstrated a higher late ceiling. V3-head comparisons are system comparisons confounded by heads, initialization, exploration and representation; they do not isolate an encoder causal effect. Primary plots and source SHA records: `runs/architecture-curve-review-20261128/architecture-validation.png`, `architecture-training.png`, `review-data.json`. V3 reference ends512; late evidence absent. Pure V2-encoder/V3-head training logs lack981/982; that32-batch training window is omitted, validation records remain complete.

Second fresh-training-seed replication uses training23 and separate evaluation17, same ordered64 layouts and action seeds. Baseline completed1024; control increment remains running unchanged. Coordinator/runtime/plan evidence: `runs/v2-seed23-replication-20261128`. Plots and per-layout paired complete-window deltas update automatically; incomplete windows receive no aggregate verdict. Seed23 baseline middle72.916667% versus seed17 81.076389%, late84.895833% versus85.9375%; this demonstrates meaningful training-seed variability and motivates paired replication, not a new architecture change. Full V3 input parity remains an open audit item.


### Seed23 control addback: complete early128 window

Second paired training seed23, evaluation seed17: control mean1.75stars/79.21875%damage/19.53125%triples versus correctedV2 1.76953125/78.58984375%/22.65625%. Triples−3.125pp, stars−0.01953125, damage+0.62890625pp. No early improvement established; continue unchanged preplanned full1024 budget to test prior middle-window gain and late parity.128 checkpoint SHA4138958608f88e8d1103bf03b96f51466d0281d09077b5fb37cb09cbecca8b25 verified. Evidence: v2-seed23-replication-20261128/seed23-early128-assessment.json.

### 2026-11-29 offline control aggregation diagnosis
Archived seed23 checkpoints0/224 and seed17 checkpoint1024 show weak within-phase control variation before final LayerNorm; projection further reduces it. This does not establish omitted fields or causal learning failure. CPU-only aggregation-skip probe adds a direct encoded-child sum/sqrt(count) residual without parameters; all12 forward/backward cases finite, sensitivity increases. Evidence: `../v2-seed23-replication-20261128/aggregation-skip-probe.json`; candidate plan adjacent. No formal model mutation or new training launched; current paired seed23 replication continues.

### 2026-11-29 aggregation residual candidate prepared, not launched
Frozen runtime: `../v2-control-aggregation-residual-candidate-20261129/runtime`. Exactly two Python source changes (control encoder opt-in and optional aggregation residual); +0 parameters, existing heads/masks/probability paths unchanged. Strict checkpoint load and CPU batching/backward checks pass in actual candidate source. Initial-policy parity and native actor/replay preflight remain required before any formal trial. Current seed23 control training remains unmodified.

Aggregation residual candidate provenance follow-up: candidate is now explicit opt-in `--legacy-control-aggregation-residual` with architecture manifest flag, default false. Exactly three runtime Python files differ (policy/config+manifest, run CLI, aggregate). Legacy manifests retain original behavior; candidate weights are evaluated with explicit candidate architecture in offline probes. Existing two-file preparation note is superseded. No formal launch or live-runtime changes.

### 2026-11-29 final delivery; user ends experimentation
User explicitly requested delivery and no further trials. Research goal paused; seed23 control stopped by SIGINT at371 batches/1484 optimizer steps, all tracked workers and observers verified stopped. Deliver full corrected V2 (original heads), preserving factual corrections. Frozen release `../../releases/corrected-v2-20261129`, default original best.pt batch960; final1024 checkpoint also retained. Selected validation61/64 (95.3125%), late9-checkpoint mean85.9375%; no superiority or100% claim.52 packaged CPU action legality/replay cases passed. No new training started.
