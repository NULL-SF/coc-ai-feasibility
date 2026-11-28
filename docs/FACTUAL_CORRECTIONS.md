# 最终保留的事实与协议修正

本表由交付包的 `evidence/correction-matrix.json` 整理，共24组。它们与网络实验的去留分开处理，均随完整修正V2交付。

| ID | 最终规则 | 实现源码 |
|---|---|---|
| transport_alternatives | 有援军兵时，部署前可选择旗帜；携带器械不提前删除旗帜；自有和援赠器械均适用。 | `coc_battle/spatial.py`、`native-engine-research/reinforcement_selection.py` |
| transport_success_lock | 首次成功部署旗帜或器械后互斥锁定；失败不锁定，卸载或死亡不解锁；同批重复或互斥组合在执行层拒绝。 | `native-engine-research/reinforcement_selection.py`、`coc_battle/environment.py` |
| transport_native_card | 选择运输方式调用原版7130，原版卡片同步；不额外推进战斗tick。 | `native-engine-research/original_deployment_actions.py`、`native-engine-research/resident_original_scene.py` |
| castle_spells | 无援军兵不提供旗帜；援军法术独立，来源、库存、等级和容量分别校验。 | `native-engine-research/reinforcement_selection.py`、`coc_battle/unified_battle.py`、`coc_battle/army_plan.py` |
| single_selected_siege | 遵守已约定的选配子集：自有和援赠器械合计最多选一台，mask与独立配兵校验一致。 | `coc_battle/army_plan.py`、`coc_battle/unified_draft.py` |
| warden_alt_mode | 仅目录HasAltMode的英雄开放模式；当前常驻英雄为永王。自身首次成功部署前可切，其他部队已下场或正式计时不影响；自身部署后及召回后禁切。 | `coc_battle/unified_battle.py`、`native-engine-research/original_deployment_actions.py`、`native-engine-research/reinforcement_selection.py` |
| warden_native_mode | 使用原版7398命令JSON loader与getter，观测和原生配置一致；不是仅改avatar。 | `native-engine-research/original_deployment_actions.py`、`coc_battle/native_policy_observer.py` |
| draft_constraints | 英雄出战数、宠物唯一归属、装备兼容/互斥、本数解锁、超级兵类型上限和所有容量受约束；可提前开战，不强制填满或强制装备；战斗不更换阵容、宠物或装备。 | `coc_battle/unified_draft.py`、`coc_battle/army_plan.py`、`native-engine-research/offense_options.py` |
| recall_native_members | 召回选择、容量、优先级和完成时机由原版执行；器械及未释放载兵不能召回，释放后的援军可召回；不是重写库存生成新兵。 传送门装备生成召回组和重部署同样走原版状态反馈。 | `coc_battle/native_policy_observer.py`、`coc_battle/unified_battle.py` |
| recall_container_identity | army/donated召回容器由法术来源决定，不等同成员原兵源；多组及同索引不同容器独立，组索引仅作执行引用。 | `coc_battle/unified_battle.py`、`native-engine-research/original_deployment_actions.py` |
| recall_state | 原对象重部署保留血量、技能使用/就绪、克隆寿命及效果；技能按原版就绪延迟开放；召回不恢复运输槽。 | `coc_battle/unified_battle.py`、`coc_battle/runtime_observation.py`、`coc_battle/native_policy_observer.py` |
| recall_no_double_count | 召回组内成员从场上实体、网格、技能候选及运动估计排除；重部署恢复，清除旧位置防止虚假传送速度。 | `coc_battle/spatial.py` |
| recall_hand_input | 召回组及所有成员作为手牌和候选内容输入，含类型、等级、血量、技能等；不只输入临时ID；数量字段不适用。 | `coc_battle/unified_battle.py`、`training/typed_entity_encoder.py` |
| guardian_projection | 18本当前阵型守护者数组正确转换原生字段；实际激活布局slot0与源配置一致，等级和坐标不改写；未知等级不编造满级。 | `native-engine-research/extended_scenario.py`、`coc_battle/attack_configuration.py`、`coc_battle/entity_observation.py` |
| building_modes | 建筑改装、武器模式、武器等级和超充配置绑定到对应实体及坐标；保持防守源配置。 | `coc_battle/entity_observation.py`、`coc_battle/attack_configuration.py` |
| runtime_truth | HP区分已知/未知/不适用；法术、克隆、活动能力、减伤列表的运行时计时和状态来自已核验原版读取，保留单位；不以配置总时长伪造剩余寿命。 | `coc_battle/native_policy_observer.py`、`coc_battle/runtime_observation.py`、`coc_battle/spatial.py` |
| visibility_and_targets | 隐藏陷阱/特斯拉不提前泄漏；触发后生命周期保留，重装不被历史触发覆盖；攻击目标为可见浅层关系，防环且实例ID不作神经数值特征。 | `coc_battle/spatial.py`、`coc_battle/runtime_observation.py` |
| clone_owner | 镜像不被当成另一个装备/宠物本体，保留自己的动态效果；技能状态关联本体。 | `coc_battle/unified_battle.py`、`coc_battle/entity_observation.py` |
| registered_input_contract | 保留新增19个运行时属性和1个关系role，旧语义ID不重排；IPC/摘要/缓存包含动态变化，训练不复用旧计算图。 | `coc_battle/entity_registry_v1.json`、`training/typed_entity_tensorizer.py`、`training/unified_transport.py`、`training/typed_entity_encoder.py` |
| execution_masks | 每个普通action后推进1原版tick，wait数量即tick数，终局按实际推进结束；数量、库存、容量、命令预算及部队/法术位置mask在采样前约束，无事后数量截断改动作概率；执行失败不按成功计分。 | `coc_battle/unified_actions.py`、`coc_battle/unified_battle.py`、`training/unified_policy.py` |
| precision_replay_saving | FP32且TF32关闭；保留严格概率回放检查、无效公共softmax bias冻结、失败批次保存、原子checkpoint和来源/注册表归档。 | `training/unified_policy.py`、`training/unified_learner.py`、`training/unified_run.py` |
| physical32 | 逻辑回放窗口256，四张学习卡统一物理上限32，按原权重累积梯度；保留32场、4轮优化与原奖励。 | `training/unified_learner.py`、`training/unified_run.py` |
| presentation | 原版动画时钟与结算推进修正保留；8766共享运输卡及两组召回2→1→0真实HUD验证。 | `native-engine-research/resident_original_scene.py`、`native-engine-research/serve_original_battle.py` |
| hero_revive | 复活法术按原版恢复原英雄；连续两次复活保留单个原对象，不生成额外英雄或重新开放普通英雄部署。 | `coc_battle/unified_battle.py`、`coc_battle/native_policy_observer.py` |
