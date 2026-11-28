> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# 结构化输入效率修正

2026-11-21。修正范围是typed输入的数据准备和重复计算，不改变注册表、网络参数形状、输入字段、聚合公式、动作约束、训练目标或超参数。

## 原因与改动

旧实现每次中央actor推理都重新遍历属性字典、多次构建Python列表和CPU/GPU数组，四个编码调用间及不同环境的相同静态定义重复计算。
新实现将实际属性快照转为数值packet，在采样进程完成后再进行IPC。场上实体、资源、上下文、操作仍保留各自全部根槽位和引用顺序。
中央encoder合并数值数组，使用批量索引和聚合。相同类型、kind、role、完整属性快照及相同子节点序列只在一次forward内计算一次，再映射回各个使用位置。
这合并的是确定性的计算，不合并世界实例、位置、数量或动作槽位；重复子边的出现次数仍保留，梯度按每次使用累加。

原始属性数组缓存以完整当前属性内容为键，容量8192。不是哈希桶embedding，键碰撞通过完整内容相等判断；属性原地修改也会生成新快照。
缓存只存NumPy原始数值与绑定信息，不含模型参数、可学习embedding或torch计算图；每次训练均重新计算可学习编码，因此无需靠detach跨更新复用向量。
相同对象地址不用于跨forward缓存。历史KV仍只属于同一episode和策略版本，未改变历史模块。

## 等价性验证

冻结优化前实现为tests/reference_typed_entity_encoder.py，只供回归和诊断，生产路径只用新实现。
验证包括CPU/GPU输出与参数梯度、重复根及重复子边、空属性、unknown/known-zero、vector分量顺序、字典及向量原地修改、数值IPC pickle往返，以及更新参数后的重新编码。
完整策略使用8张不同TRAIN阵型和实际新配兵，在相同参数下比较GRU及Transformer两组。
动作相同，最大log-prob差约3.82e-6；两组梯度相对误差约2.73e-6、1.93e-6，属于等价计算路径的正常浮点累计差异。
不承诺长时间随机训练轨迹逐bit相同；输入信息、目标和可学习梯度不因缓存被删除或截断。

该批次每场384至430个可见对象，中央actor batch8中位推理耗时由约329/342ms降至49/51ms，两组约6.7倍。
这是同机微基准，端到端采样还包含原版模拟、并行worker准备、IPC、批处理等待；正式吞吐以恢复后完整batch为准。
证据：fixed-army-anchors/typed-memory-comparison-20261121/input-optimization/reference-equivalence.json。

## 训练连续性

两组修正前都仍为第0次更新。恢复保存的latest.pt，包括相同模型、优化器和随机状态；不重新初始化，不更改配兵、batch256或CPU/GPU分配。
停止时尚未完成的采样批次没有进入优化器，归档其日志并从保存点重新采样；初始验证保留。
两组都使用同一效率修正后恢复，避免对照一组快路径、一组旧路径。

## 第二阶段：真实采样的大头

第一阶段实测并未恢复旧版吞吐：Transformer首批256场采样344.61秒、双卡更新62.56秒；旧单组四卡相邻批次约采样48–50秒、更新20–21秒。两组当前各分一半CPU和两张GPU，不能把单组硬件预算相同看待，也不能把推理微基准倍数当成完整训练倍数。

真实64场、16worker线程剖析显示：平均推理batch仅1.98、最大2；infer线程约126.9秒中，队列接收62.7秒（其中解包30.2秒、管道读取32.3秒），模型调用60.2秒；轨迹collector另有约14.3秒解包（线程有重叠，不能直接相加）。采样而非Transformer历史是首要大头。

已修正两个机制：
1. 3ms合批截止时间仅限制等待新请求；已排队请求即使前一个解包耗尽时间也继续收取，最多达到既定max_batch。新增慢解包队列回归，确保不会被切成batch2。
2. numeric packet v2将数千小NumPy对象合成每份观测的少数连续数组，节点只携带所属切片索引。内容键做可逆压缩并复用相同字节对象；非有损压缩、非hash embedding。旧数值packet读取仍可用。

第二阶段93项回归通过，另有原地变更/梯度等16项相关复核。相同8图策略log-prob最大差不超过3.82e-6，梯度相对误差约2–3e-6。两组各16场原版采样、单/双卡更新及重放再次通过。
第二次恢复保留GRU version0和Transformer已完成的version1，以及各自优化器/随机状态；只归档未完成的下一批。GRU诊断期间暂停约200.7秒，记录在profile-pause.json，墙钟比较需扣除诊断停机；按对局数与更新轮数的比较不受影响。
后续完整batch的采样/更新、平均合批及总吞吐单独记录，不能仅据更小的IPC耗时宣布恢复旧版速度。

## 第三阶段：只在推理期间复用未改变的实体

第二阶段整批实测：GRU采样294.65秒、更新62.01秒；Transformer采样276.95秒、更新59.67秒。平均合批约5.4，已恢复合批规模，完整吞吐仍未恢复旧单组四卡。
原因仍包括未变实体反复编码，因此增加4096项、约1MiB GPU数据表的推理根节点缓存：内容涵盖类型、kind、role、全部属性及所属配置；不同位置/血量/设置不会误合并，实例和动作槽位仍逐项回填。
内容摘要只作缓存索引，不进入模型，命中时校验描述；容量有LRU上限，不持有训练计算图。

生效条件为无梯度、无autocast且已完成数值packet准备。训练的forward/backward始终绕过此缓存；每次参数原地更新、加载或设备改变都会使参数版本签名变化并清空缓存。缓存不写入state_dict或优化器。
另在一次有梯度forward内提前识别相同的完整配置子图，跳过重复遍历；只复用同次计算图，不跨更新缓存可学习结果。

95项回归通过，包括真实Adam更新后失效、加载失效、梯度仍到达、LRU容量/淘汰及摘要冲突检查；两组各16场原版预检再次通过。
相同8图缓存热态完整策略与冻结旧实现比较：动作一致，log-prob误差≤3.82e-6、梯度相对误差约2–3e-6。热态微基准约13–15ms，只说明重复观测的最好情况；实际单位移动/受伤会失配，因此不将该倍数当正式采样加速。
恢复保留GRU version1、Transformer version2以及各自优化器和随机状态；首批实际采样及更新将另存end-to-end-audit.json。

额外试过整份IPC消息无损压缩：同机48消息实测不压缩0.151秒、压缩0.203秒，未采用。这说明不能只根据字节数缩小就断言更快。


用户决定两组从头训练。当前正式对照：`typed-memory-comparison-20261121-final`，两组目录分别为 `typed-memory-gru-fresh-20261121-final` 和 `typed-memory-transformer-fresh-20261121-final`。全新 seed17 初始化，不恢复历史权重、优化器或随机数状态；超参数和资源分配保持原对照设置，监控8766已切换。旧目录仅保留诊断记录。当前实际端到端速度尚未恢复旧版四卡单组水平。


本次定位到的具体实现问题：

1. `training/process_rollout.py` 的 actor 在每个决策时调用 `inference_observation`，但没有保存转换结果；战斗结束发送训练轨迹前再次对所有原始观测转换。已加入按单场战斗管理的 `EpisodeObservationTransport`，训练轨迹复用实际发送给 actor 的同一份数值快照，异常和正常退出均释放。
2. `typed_entity_tensorizer.py` 的数值协议3虽然合并了 numpy 数组，但仍传输大量嵌套 `NumericNode` 和 `AttributeSlice`。同进程 collector 解包轨迹时占用 GIL，会拖延 inference 线程向 CUDA 发起小算子。持续解包压力实验验证机制，但该压力实验倍数不能解释为实际训练提速倍数。
3. 新增仅用于内部传输的扁平协议4：节点元数据、属性表、子节点边、根索引使用数组，完整内容键和摘要保留；接收端只为实际访问节点创建轻量视图。不改实体输入语义、网络维度、参数、动作或优化算法；梯度路径仍完整计算。
4. 实际34帧战斗快照的解包从0.187秒降至0.038秒，约5倍；包字节数并未下降（1.30MB至1.32MB）。这是减少 Python 对象还原，不是压缩或删属性。CPU输出和梯度逐位一致；单测额外校验张量化后所有输入数组逐位一致，GPU结果按原有浮点误差范围验证。
5. 静态观测微测不足以代表正式训练。真实动态快照、不同 train/eval 模式、冷启动与热缓存均会影响结果。整个测试套件首次宽泛发现203项中2项旧模块兼容/精度问题，以及新测试误用GPU逐位一致的要求；后者已改为校验输入数组逐位一致并使用现有GPU误差范围。不能把该次全套执行声称为全部通过。

旧诊断目录 `typed-memory-comparison-20261121-final` 保留CPU构建、打包、真实动态观测与解包对照。下一次正式目录为 `typed-memory-comparison-20261121-flat`，按用户要求从零初始化；完整采样轮次数据出来前不声称恢复旧吞吐。


逐段对照旧四卡执行路径：`multigpu_grpo.py`仍然以episode分片、同步求梯度、每批64/3epochs/12步更新；`recurrent_replay.py`仍为16步窗口。新增的输入树遍历位于每次backbone前向之前。相同16帧实体根重复12次的CPU剖析：旧数值节点0.360秒、flat视图0.554秒。该54%差距不能直接解释完整更新翻倍。已增加`replay_payload`，每个训练观测仅在进入多卡线程前恢复一次数值节点，后续epochs复用原始数组；学习参数和梯度不缓存。此补丁尚未加载到现有训练进程，不能把当前吞吐当作补丁效果。


回放修复已部署到全新实验 `typed-memory-comparison-20261121-replayfix`。同一数值包在多卡更新入口物化一次，而非每次前向都创建FlatNode视图；新增`input_preparation_seconds`单独记录该成本。12项针对性测试通过，两组32场native及GPU梯度验证通过：回放最大log-ratio误差均9.54e-6，GRU/Transformer单多卡梯度相对误差分别1.84e-5/5.31e-6。8766已切换新实验。初始模型和优化器从零，不加载旧checkpoint。


回放修复首轮真实结果：GRU/Transformer采样约136/135秒。Transformer更新85.84秒，其中新增`input_preparation_seconds`为39.14秒，剩余回放约46.70秒。说明回放访问成本已回到扁平化前水平，但逐帧物化重复静态配置本身成为开销，不能把这轮标为完成。

进一步修复：`replay_payload(payload,memo)`在整个256场batch内按完整内容摘要与完整描述符校验复用原始NumericNode。重复定义在命中时不遍历其子树。只缓存不可学习的原始输入，绝不缓存训练embedding或梯度图；memo在update结束释放。544帧重复战斗快照的恢复时间从3.02秒降到0.764秒，约4倍；测试确认IPC独立副本可复用同一节点，输入数组及梯度验证通过。正式实验改为`typed-memory-comparison-20261121-replaybatch`，全新初始化，旧记录保留。


批次内原始节点复用首轮实际完整训练：
- typed-memory-gru-fresh-20261121-replaybatch: 采样140.86秒，更新45.19秒（包含输入准备11.02秒），回放误差5.7e-06，拒绝动作0。
- typed-memory-transformer-fresh-20261121-replaybatch: 采样135.61秒，更新43.57秒（包含输入准备10.32秒），回放误差5.7e-06，拒绝动作0。


进一步优化候选及实现：合并实体、库存、上下文、操作的TypedEntityEncoder调用。同一次战斗前向将所有根节点合并一次编码、按原顺序切片；库存仍按原公式池化。16步TBPTT窗口的动作属性也一次编码，逐时间步只切片，带参数结果仅在同一个autograd图内复用，窗口后不保留，参数更新后重新计算。

8帧真实动态快照局部实验：属性编码前向+反向45ms→23ms，完整策略59ms→37ms。关闭cuDNN TF32（与正式训练一致）后，最大动作logprob误差3.81e-6、梯度相对误差1.57e-6。不能将局部1.6倍宣称为整轮1.6倍。新增测试对照旧逐步回放，覆盖GRU/Transformer、3/19步ragged序列、跨16步detach、全部可训练梯度；11项相关测试通过。

此外，观测中的legacy配置属性、entity_properties、旧features仍占用带宽，typed表中int64属性索引也是明显体积来源。但删减/改宽度目前仅做审计，未作为已验证的整轮提速。


数值保证澄清：合并编码和复用autograd分支保证数学计算语义及梯度贡献相同，但改变GEMM批形状及梯度累加顺序，不保证bitwise一致。实测动作logprob误差3.81e-6、梯度相对误差1.57e-6。因此不能把这一项表述为数值完全相同或保证最终checkpoint相同。严格逐位一致的优化应优先限于传输、原始输入缓存及删除未读字段，并保留原网络算子布局。


本轮继续排查：34帧真实动态战斗快照有32059次原始节点出现，但仅1919种完整内容；节点重复94.01%，属性记录重复91.70%。`tools/benchmark_typed_delta_transport.py`为独立原型，仅按整场战斗字典传输首次出现的数值节点、后续传完整摘要引用；完整描述符/重置/异常恢复的生产整合仍需开发。typed载荷序列化总字节29,194,368→3,234,626（减少88.92%），重组后各项张量化数组逐位一致。此数值仅typed载荷，不包含grid、动作mask、其他顶层字段，不代表整轮快9倍。当前正式训练仍为grouped版本，未加载此原型。

合并编码版本首轮实际结果：{"typed-memory-gru-fresh-20261121-grouped": {"version": 1, "collection_seconds": 137.75178880710155, "optimizer_seconds": 38.4376514130272, "input_preparation_seconds": 10.760475651128218, "initial_replay_max_abs_log_ratio": 5.7220458984375e-06, "rejected_commands": 0}, "typed-memory-transformer-fresh-20261121-grouped": {"version": 1, "collection_seconds": 130.9847914900165, "optimizer_seconds": 36.999179356964305, "input_preparation_seconds": 10.215779590187594, "initial_replay_max_abs_log_ratio": 7.62939453125e-06, "rejected_commands": 0}}


增量传输真实链路试验：新增`training/typed_delta_transport.py`，单场战斗内按完整内容键与描述符校验复用原始节点，动态节点内容变更会发新记录；按task_id隔离接收字典，收到终局结果即释放。`ProcessRollouts(delta_transport=False)`默认关闭，不改变当前正式运行；仅诊断脚本显式开启。新增测试覆盖动态hp、重复操作槽位、共享子节点、重复子边、新episode字典完整发送和输入数组逐项一致。12项相关测试通过。`tools/benchmark_typed_delta_sampling.py`比较16worker、32场热身后真实native采样、显式每场随机数状态；当前正式进程同时运行，因此短期时间可能受争用影响。整轮训练收益不能从单独载荷字节数推算。

增量请求传输真实采样对照完成：普通模式32场热身后采样26.840秒，增量模式19.962秒，吞吐提升34.5%；每场战果/决策数/拒绝动作结果完全一致。两组请求数均1088。仅改请求IPC，终局训练轨迹仍保持原表示；当前正式训练尚未开启该选项。测试期间有并发正式训练，需用完整256场运行确认稳态收益。


用户要求切换后，增量传输正式运行已启动：`typed-memory-comparison-20261121-delta`，两组配置`runtime_overrides.delta_transport=true`，不加载checkpoint/optimizer。真实32场及多卡梯度验证通过：GRU/Transformer回放误差3.81e-6/7.63e-6，梯度相对误差5.12e-6/4.62e-6。

继续排查的新候选：worker目前先完整numeric_payload，再flat_payload，再构造delta包；对重复数据仍做了两次完整中间表示转换。独立原型`tools/benchmark_direct_delta_encoding.py`直接从raw typed节点生成增量包，仅对新内容创建数值属性数组，跳过完整表拼接和FlatNode图。64帧静态初始场景局部耗时1.210秒→0.390秒；张量化后所有输入数组逐项一致。尚未测动态真实采样，不作为正式训练提速宣称，当前运行未加载该原型。单标量属性缓存另测1.212秒→1.119秒，收益小，未采用。


正式delta运行前三轮检查：GRU采样137.2/139.7/140.7秒、更新38.6/38.3/35.4秒；Transformer采样131.5/140.3/137.7秒、更新38.7/39.1/38.7秒。合计约175场/分钟，旧四卡约219场/分钟，未追平。正式吞吐未复现短测34%收益，不能将其声称为正式提速。平均推理batch约3.4，小于之前约4；调用数增加可能抵消传输收益，仍需验证具体因果。

下一候选接入诊断：`RawDeltaEncoder`直接从raw属性生成完整内容键，仅为新节点生成数值数组；`EpisodeObservationTransport.prepare_direct_delta`同时保存本地数值快照供终局replay使用，跳过每帧numeric整表及flat中间包。`ProcessRollouts(direct_delta=False)`默认关闭，不改变正式进程；`tools/benchmark_direct_delta_sampling.py`在诊断中显式启用。15项相关测试通过，覆盖数组完全一致、动态更新、重复根槽位/边、历史TBPTT及梯度。真正速度以真实采样对照为准。

直接raw→delta真实采样对照完成：16worker、每场独立固定RNG、两种模式各热身16场后测32场；当前增量版27.938秒，直接增量版18.334秒，吞吐提升52.4%；每场战果/决策数/拒绝命令完全一致、请求数均1088。采样时间包含终局训练轨迹返回；正式训练未开启direct_delta，完整256场收益待确认。


用户要求切换后，当前正式训练更新为 `typed-memory-comparison-20261121-direct`，两组开启 `delta_transport=true,direct_delta=true`，跳过完整中间打包并复用数值快照供回放。两组随机初始化，不加载旧模型/优化器；超参数和资源分配保持不变。15项相关测试、32场native战斗及多卡梯度验证通过，8766监控已切换。


用户明确取消展示资源预留：原始战斗展示服务及CocReference模拟器已停止，8766改为轻量静态训练监控。全部16物理核按8+8均分（GRU逻辑0..7,16..23；Transformer8..15,24..31），运行中训练及其native子进程/线程已原位调整affinity，保留当前权重与进度。runner仅重新接管现有PID以加载新资源协议。GPU1不再保留展示，当前两组learner仍使用0/2与3/4。默认准备脚本及监控说明已同步取消展示预留。


用户澄清：保留展示功能，只取消专用CPU核心预留。之前停止展示并用静态HTTP替换8766是错误理解，现已撤销：恢复serve_original_battle和CocReference模拟器，/api/configuration/townhalls恢复200 JSON。训练仍可使用全部16物理核，展示不绑定专用核心；不得再将“不预留核心”解释为关闭展示服务。


直接增量正式运行前三轮：GRU采样132.43/124.25/119.97秒、更新27.46/27.14/27.59秒；Transformer采样126.89/120.80/115.12秒、更新27.57/26.95/27.75秒。第3轮两组合计约211.7场/分钟；旧四卡末10轮中位数每256场70.159秒，即218.93场/分钟，差约3.3%。该阶段存在展示服务资源配置调整，应以后续完整运行持续记录为准，不把短测1.52倍直接当作正式收益。

另一候选排除：真实34帧actor train/eval模式局部对照约0.0900/0.0914秒，无实质收益，未部署。继续测试3ms/10ms推理合批等待，严格保持batch训练超参数不变，仅改变请求调度窗口；诊断脚本`tools/benchmark_inference_wait.py`显式固定每场RNG并比较决策/战果。

合批等待独立真实采样对照：3ms 21.357秒、10ms 16.563秒，吞吐提升28.9%；各1088请求、逐场战果/决策数一致。批数272→195。并发正式任务影响短测计时，尚未修改正式配置；须以完整轮次确认。另审计发现delta后旧字段及未读entity_arrays列仍占完整请求约33.7%，仅做体积审计，未宣称吞吐收益。

### 10 ms 合批正式切换

两组 direct 实验均从第 6 轮 latest.pt 恢复模型、优化器和 RNG，运行时 inference_wait_seconds 从 0.003 改为 0.010；batch=256、minibatch=64、3 epochs、16 workers 及网络/输入协议不变。重启时尚未完成的采样批次重新采集。新 trainer PID 为 1610131（GRU）和 1610132（Transformer）。manifest 已确认实际加载 0.010。8766 townhalls API 仍返回 200 JSON，无展示专用 CPU 核心。

32 场独立对照已有约 29% 采样吞吐收益；正式整轮收益待新完整 update，不能将局部比例直接作为整轮结论。另新增 tools/benchmark_compact_inference.py，只在独立基准中移除 typed 推理未读取的旧字段及冗余 entity_arrays，完整 replay 保留；尚未部署该候选。

独立 compact 推理实测完成：同为 10 ms、16 workers、显式逐场 RNG，预热后 32 场 full 18.352875 s / compact 16.109957 s，吞吐比 1.139226；两组逐场 score、decisions、rejected 一致。仅精简推理传输，完整 replay 原样保留。该测试与正式训练并发，单次测量不代表整轮稳态收益，候选尚未部署。结果位于 typed-memory-comparison-20261121-grouped/compact-inference-benchmark.json。5 项 batch-drain/delta/episode-transport 回归测试通过。

### Compact typed IPC 正式启用

启用 runtime_overrides.compact_transport=true，两组从第 7 轮 latest.pt 恢复（新 trainer PID 1712970/1712971），保留 10 ms 合批。精简仅发生在 worker 发出推理请求前，EpisodeObservationTransport 保存的完整 replay 不变，typed attributes 也不变。开关默认关闭，要求 direct_delta、delta_transport、packed_observations 且无 tactical context。恢复配置比较仅额外豁免该传输开关，不放宽训练设置检查。6 项回归通过；8766 townhalls API 返回 200 JSON。独立基准已切换调用生产 compact_typed_inference，避免维护两份实现。正式整轮增益待运行记录。

首个 compact 正式完整轮次（update 8）: GRU collect 131.848984 s / update 28.518474 s，Transformer 127.259216 s / 25.102462 s；两组采样+更新有效吞吐合计 196.59 battles/min，旧四卡末 10 轮中位口径 218.93，低 10.2%。此轮每组首次 16 个 reset 约 22 s，后续 reset 平均约 0.30/0.33 s，包含重启冷启动，不代表稳态。不能直接从整轮减去累计 reset 时间（worker 并行且阶段重叠）。仍需观察后续完整无诊断轮次。
