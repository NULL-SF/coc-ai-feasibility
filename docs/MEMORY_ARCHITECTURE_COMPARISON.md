> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

# GRU 与因果 Transformer 历史模块对照

2026-11-21。用户要求停止当前单组、两组从零重跑并平分CPU。旧run保留为历史，不复用权重、优化器或轨迹。

## 比较对象

两组均为typed-entities-v1固定新配兵、同一hybrid空间/实体主干、同一动作头。只有combat历史模块不同；未使用的draft分支仍保持相同GRU。

| 项目 | GRU组 | Transformer组 |
|---|---|---|
| 历史模块 | GRUCell256 | 2层pre-norm因果Transformer，宽256，4头，FF1024，GELU，dropout0 |
| 时间顺序 | 递归状态 | Rotary决策序号；真实时间与间隔由共同context输入 |
| 历史状态 | 256维隐藏状态 | 每层最近128个决策的KV；逐步滑动，不是每128步清空 |
| 总参数 | 2,985,510 | 4,170,790 |
| GPU | cuda:0/2 | cuda:3/4 |
| CPU逻辑编号 | 4..9及20..25 | 10..15及26..31 |
| 采样进程 | 16 | 16 |

两组各6物理核及对应超线程；物理核0..3及超线程16..19继续留给展示，GPU1保留。子进程继承affinity。
两组共同的219个非combat.memory参数张量在seed17下逐元素相同；Transformer初始化在独立随机状态中完成，避免改变后续动作头初始化。
参数量未强制匹配，因此实验比较的是这两个具体可部署架构，不能把差异全部归因于注意力本身。

## 输入与训练

每个决策先由相同typed编码器/hybrid生成256维当前状态表示。context已经包括上一动作、实际资源身份、结果和时间间隔，两组使用相同信息，不给Transformer另加额外历史事实或未来动作。
Transformer单步只读已缓存历史KV和当前输入，不能读取未来。episode初始cache全零并计数0，不同战斗cache隔离。
各层128长度缓存意味着每层直接注意力窗口128；深层KV本身包含更早上下文，不宣称这是严格原始输入128步截断或无限无损记忆。

原生动作、数量、掩码、GRPO、组32、batch256、minibatch64、3epochs、头LR3e-5/骨干1e-5、奖励、WAIT及256更新预算不变。
21张train/6张validation，无独立test。每8轮6图×3采样验证，每32轮6图greedy；初始验证单独记录。
实际主干与动作头不变；不是再次比较地图Transformer和CNN。

PPO从每条episode起点重放以重建当前参数下历史，不保存采样KV作为训练真值。两组按相同16决策窗口TBPTT，边界detach，状态继续携带。
因此并未声称Transformer能跨整个128步反向传播；两组梯度时间跨度一致。后续比较更长BPTT需独立实验。
actor缓存只在同一策略版本的episode内使用；batch结束后才更新，下一批重置，不跨版本复用缓存。

## 验证与判断

测试包括：流式KV与完整因果序列前向一致、窗口滑动、独立/合批与重置一致、梯度、ragged轨迹跨16步重放概率一致、checkpoint及共同初始权重一致。
两组各16场真实原版新配兵对局，分别比较单卡/各自双卡GRPO梯度和概率重放，预检权重丢弃。
证据保存于fixed-army-anchors/typed-memory-comparison-20261121下的tests.log、preflight-gru和preflight-causal-transformer。

主要比较训练场数相同时的验证三星/星数/摧毁率，同时看greedy表现、实际墙钟和吞吐。也报告参数量与资源安排。
短期没有提升不直接判架构失效；不预先承诺Transformer必然优于GRU。

监控沿用 http://127.0.0.1:8766/typed-superarcher-training.html ，同页显示两条曲线，原实验目录保留。

## 启动记录与验收结果

两组已在后台同时启动，当前首先执行初始验证，随后每组收集首批256场。旧单组已停止，记录保留。
89项回归通过；两组各16场原版预检通过，单/双卡梯度相对误差分别约4.16e-6、4.16e-6，采样重放误差在约1.15e-5以内。
浏览器实测同页显示运行2组，无JavaScript错误；实际进程CPU affinity与协议一致。
参数量和CPU/GPU配置见上表；各组耗时与成绩以正式监控为准。

效率修正：两组第0次更新时暂停，保存点恢复相同输入的数值packet和共享计算路径，不改架构或学习参数。记录见 [结构化输入效率修正](TYPED_INPUT_PERFORMANCE.md)。


用户决定两组从头训练。当前正式对照：`typed-memory-comparison-20261121-final`，两组目录分别为 `typed-memory-gru-fresh-20261121-final` 和 `typed-memory-transformer-fresh-20261121-final`。全新 seed17 初始化，不恢复历史权重、优化器或随机数状态；超参数和资源分配保持原对照设置，监控8766已切换。旧目录仅保留诊断记录。当前实际端到端速度尚未恢复旧版四卡单组水平。


当前正式对照已切换到 `typed-memory-comparison-20261121-flat`：修复 actor/replay 重复数值打包、嵌套数值对象反序列化争抢GIL的问题。仅改变内部传输表示，不改变结构化输入语义、网络、配兵和训练超参数。两组随机初始化重新开始；12项针对性测试和32场真实native战斗及GPU更新验证通过。8766原监控地址继续有效。


最新运行目录为 `typed-memory-comparison-20261121-replaybatch`。在保留flat传输的同时，整个训练batch只恢复一次相同原始节点；不缓存带参数的编码、不改网络和学习超参数。两组重新随机初始化，32场native+GPU更新验证以及12项针对性测试通过。监控8766已切换此目录。


当前对照目录更新为`typed-memory-comparison-20261121-grouped`：同次前向合并typed根编码，TBPTT窗口内复用动作属性编码。GRU/Transformer从零、相同原超参数；11项相关测试和32场native/GPU更新验证通过。局部完整策略前后向59ms→37ms，整轮收益待正式日志确认。8766已切换。


当前正式训练已切换`typed-memory-comparison-20261121-delta`：启用episode级增量请求传输，GRU/Transformer全新随机初始化、超参数与资源分配不变。32场native+多卡梯度验证通过；8766监控已切换。


用户要求切换后，当前正式训练更新为 `typed-memory-comparison-20261121-direct`，两组开启 `delta_transport=true,direct_delta=true`，跳过完整中间打包并复用数值快照供回放。两组随机初始化，不加载旧模型/优化器；超参数和资源分配保持不变。15项相关测试、32场native战斗及多卡梯度验证通过，8766监控已切换。


用户明确取消展示资源预留：原始战斗展示服务及CocReference模拟器已停止，8766改为轻量静态训练监控。全部16物理核按8+8均分（GRU逻辑0..7,16..23；Transformer8..15,24..31），运行中训练及其native子进程/线程已原位调整affinity，保留当前权重与进度。runner仅重新接管现有PID以加载新资源协议。GPU1不再保留展示，当前两组learner仍使用0/2与3/4。默认准备脚本及监控说明已同步取消展示预留。


用户澄清：保留展示功能，只取消专用CPU核心预留。之前停止展示并用静态HTTP替换8766是错误理解，现已撤销：恢复serve_original_battle和CocReference模拟器，/api/configuration/townhalls恢复200 JSON。训练仍可使用全部16物理核，展示不绑定专用核心；不得再将“不预留核心”解释为关闭展示服务。
