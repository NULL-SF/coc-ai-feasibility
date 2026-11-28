当前项目导航、无渲染训练 API、拆分及覆盖状态请先看 ../README.md。
英雄身体渲染仍未通过，见 ../docs/HERO_RENDERING.md；以下为阶段历史记录。

当前可用入口：原版 GPU 战斗（2026-11-13）
------------------------------------------
浏览器入口 http://127.0.0.1:8766/，VS Code Remote SSH 需转发 8766。
原版 ART GameMode、相机、建筑/角色显示对象、Stage/GLES 已连接原版逻辑。
支持点击下兵、指定坐标、暂停/逐步、配置阵型/兵种/等级/法术、导出状态。
原版最小完整进攻：881 个状态帧与历史无渲染参考全部一致，221 张 GPU 画面
生成完整录像 visualization/original-baseline.mp4；浏览器点击三次部署均返回0。
图形源于原版 GPU 读回，JPEG 仅为浏览器传输压缩。不是网页重画角色。
原版字体已加载；部分官方界面交互、原生进程内清理仍未全部验证。
显示更新现使用正确的0.016秒时间增量，并包含原版粒子和相机更新。
早期错误时间参数的视觉结果保留在 visual-matrix-pre-timing-fix/，不作当前渲染验收。
组件有明确 OS/配置存储/离线客服 SDK 适配及启动对象图装配；不能声称
完整官方客户端100%一致。详细边界和复现见 ORIGINAL_RENDERING.md。
服务 systemctl --user status coc-original-battle.service；源码 serve_original_battle.py。
以下保留历史阶段说明，NullContext 指历史无渲染验证路径。

部落冲突原版战斗引擎：最小可运行实验
====================================

历史进展：真实 Android 无渲染组件执行（2026-11-13）
---------------------------------------------
已启用 KVM，原签名 APK 已安装到隔离的 API30 x86_64 Android。
完整客户端仍在 nativeLoad 阶段报 smxuhbhxh.ae: 02，原因未确认。
独立组件宿主在真实 Bionic 中成功加载原始 libg.so 和依赖，完整构造函数、
119 张 CSV、六个 packed 索引及236项引用解析已执行完成；不再经过 Python libc 模型。
组件显式选择原版 POSIX 资源后端，读取从 APK 提取的真实文件；完整客户端
使用 Android AssetManager，因此组件通过不等于客户端通过。渲染仍为原版 NullContext。

新增验证发现原版 RNG 构造依赖库加载后的16秒时间阈值：初始化过快时
种子相差1，校验和不一致。见 android-checksum-diagnosis.json。
initialize_android_engine.py 等待真实时间条件满足，不修改原版时钟/种子/指令。
真实 Android 的48项复测已全部通过：46项完整战斗、2项非法部署；共38472帧。
每项使用新进程，原版校验和及提取状态逐帧一致；保存轨迹和源码哈希已再次复核。
原版 GLES 工厂另已创建有效的 GLES3/GLSL300、1280x720 EGL 窗口画布，
尚未提交原版场景绘制、输出游戏像素。见 android-renderer-probe.json。
该图形验证独立于仍使用 NullContext 的战斗矩阵。
复测范围与结果以 android-matrix/summary.json 为准，不能声称官方100%一致。

运行真实 Android 路径（先启动已有原生宿主及仅监听回环的调试服务）：
  .venv/bin/python native-engine-research/initialize_android_engine.py <guest_pid>
  .venv/bin/python native-engine-research/compare_android_battle.py <guest_pid> --case baseline
每个独立验证场景使用新的宿主进程；历史 Unicorn 轨迹缺少源代码哈希绑定。

以下为较早的 Unicorn 路径说明；最新边界以上述记录为准。

目标与当前范围
--------------
固定国际服 APK 18.647.5，内置资源版本 18.647.3。执行恢复后的 x86_64
libg 原始指令，通过 Unicorn 提供有限 C/C++ ABI 服务，不调用宿主 dlopen。
原版战斗、寻路、命令验证和伤害计算没有用自编规则替换。
场景输入是自定义大本营2级、加农炮1级以及20个1级野蛮人；NPC1提供原版
NPC配置，日历显式指定为无事件，进程时间固定，种子输入为0。
这不是所有兵种/模式均已验证的完整训练环境。

已完成的进攻
------------
初始化原版数据表和六个 packed 索引，完成236项交叉引用初始化。
原版 sc3dNullContext 提供空渲染后端；不依赖 GPU 或游戏画面识别。
原版命令7885通过JSON加载器、正常队列执行，20次返回码均为0。
原版对象列表确认实际加载了大本营和加农炮。
摧毁率从0到50再到100；第795次推进后原版 GameMode 返回结束。
轨迹、单位坐标、对象类型及命令返回值见 international-18.647.5/minimal-battle.json。
固定输入重复结果见 battle-repeatability.json；记录完整轨迹的SHA256，
逐次比较命令结果、终局、结束步数、摧毁率及剩余军队。

查看与复现
----------
在浏览器中打开 international-18.647.5/battle-replay.html。
该页面独立嵌入轨迹，仅播放已记录状态，不实现战斗逻辑。
可播放/暂停、拖动进度、调整采样帧播放速度。
建筑仍保留对象，尚未解析单体HP；不要用图形颜色推断单栋建筑存活。
浏览器交互验证记录：replay-browser-check.json。

从项目根目录 /home/kemove/coc-ai-feasibility 运行：

  .venv/bin/python native-engine-research/probe_first_battle.py
  .venv/bin/python native-engine-research/run_minimal_battle.py
  .venv/bin/python native-engine-research/build_battle_replay.py
  .venv/bin/python native-engine-research/verify_battle_repeatability.py

前两步分别从已完成的资源初始化检查点、已加载战场检查点恢复。
verify_battle_repeatability.py启动100个独立进程，避免把未验证的原版析构
过程视为已完成。它会重写重复验证报告，不会执行网络对战。

资源初始化从头重建的脚本顺序：
  probe_native_init.py（原版 DT_INIT，需足够指令/时间预算）
  recover_function_map.py / build_code_index.py（分析索引，非战斗替代）
  decode_assets.py（原APK资源）
  probe_logic_tables.py
  probe_battle_initialization.py（内部加载packed索引，支持中间检查点恢复）
  probe_first_battle.py

签名APK、ELF、内存镜像是不同产物。libg-init-memory.bin 是DT_INIT后内存
快照，不是可直接运行的ELF。所有这里记录的函数地址均为该版本模块偏移。
脚本和 analysis-requirements.lock.txt 保存依赖；大量反汇编与旧探测报告是
历史定位证据，最新战斗报告优先于早期“尚未执行战斗”的报告范围说明。

关键原版入口（模块偏移）
------------------------
  0x102da60  GameMode构造
  0x1031230  NPC进攻加载
  0xe02c60   当前命令工厂，7885为已验证的下兵命令
  0xe124b0   下兵命令JSON加载
  0xe06550   命令入队
  0x102eb00  推进与战斗结束检查
  0xe06d9e   命令execute返回后的观测点
  0x12dc9c0  Quago SDK元数据边界，本地记录并返回

边界与下一步
------------
QuagoManager.setKeyValue 的DEX方法只在SDK初始化后转发元数据。实验在此
边界本地记录上报；没有伪造命令返回、战斗状态、伤害或结束标志。
C/C++内存、单线程锁、字符串、格式化及少量数学函数由私有运行时提供。
其跨平台浮点和ABI行为尚未与同版本官方对局逐帧校准。
完整Android启动在locale初始化仍有未建模依赖；不影响已验证的小战斗路径。
单个野蛮人对照中只部署1个、保留19个军队，20000步内没有结束且摧毁率0，
因此不把该对照说成完成战斗，也不声称已经验证通用计时/超时规则。
尚未验证墙、陷阱、法术、英雄、援军等；尚无单体HP提取、通用训练API、
原版进程内清理/重置验证，也没有官方实战一致性结论。

多场景逐帧验证（2026-11-13）
---------------------------
已完成48项场景，每项两个独立进程重跑：46项完整战斗和2项非法部署。
总计比较38472对逐帧状态，全部一致；帧指原版subtick，不是视频渲染帧。
每次推进都调用原版0x1031c60(mode,0,1,1)取得GameMode校验和，开启所有
对象类型和avatar校验，同时比较提取出的坐标、HP、库存、等级和结果的SHA256。
这是重复确定性验证，尚无同版本官方参考轨迹，不能声称已与官方实战逐帧一致。

新增了原版普通进攻入口0x10305b0，代替NPC固定军队规则来验证法术。
原版等级commodity enum=1（0-based）；enum6不是普通兵种等级。所有配置
均经过原版库存/等级getter确认。原版生命值组件编号2，当前HP+0x20、最大HP
+0x1c，以100倍定点单位记录；47项兵种等级HP、136项建筑HP均与APK CSV一致。

覆盖：六种部署位置（含半格与角落）、8类独立兵种的1/3/5级、天使混合军队、
建筑3/5级、闪电/治疗/狂暴/冰冻/急速/毒药1/3级、围墙和跳跃，以及两类非法部署。
12项实际效果检查通过，包含闪电150/210点伤害、治疗/天使回血、狂暴与急速
改变战斗时序、冰冻推迟加农炮伤害、跳跃改变围墙战斗时序。
毒药仅验证施放、库存、生命周期与重复确定性，场景没有防守兵，未验证毒伤/减速。

复现整个矩阵（会重用已存在的逐帧产物；要强制重跑，可先把matrix/*.run*.json.gz
移到备份目录；不要删除APK或初始化检查点）：
  .venv/bin/python native-engine-research/build_validation_matrix.py
  .venv/bin/python native-engine-research/verify_validation_matrix.py
  .venv/bin/python native-engine-research/analyze_validation_matrix.py
  .venv/bin/python native-engine-research/publish_local_replays.py

matrix/validation-summary.json：逐帧比较与命令结果
matrix/mechanics-validation.json：资源数值与法术效果检查
matrix/*.run1.json.gz 和 *.run2.json.gz：每次原版推进的完整观测轨迹
matrix/browser-check.json：浏览器交互验证

远程Linux可视化
---------------
无需安装Linux桌面。在项目根目录启动（本次已在127.0.0.1:8765启动）：
  .venv/bin/python native-engine-research/serve_visualization.py

VS Code Remote SSH底部的“端口/Ports”->“转发端口/Forward a Port”->输入8765，
再点击该行浏览器图标。浏览器运行在你自己的电脑上，网页从SSH服务器转发。
通常是 http://127.0.0.1:8765/；若VS Code分配了不同本地端口，以端口面板显示为准。
服务器只提供visualization目录中的网页与报告，不提供APK或进程内存检查点。
支持搜索/切换场景、播放暂停、逐帧前后移动、速度调节、点击对象查看生命值。

普通进攻关卡的加载会对输入阵型应用原版边界偏移，原版观测坐标是权威结果；
可视化和法术目标使用已观测的原版坐标，不假定与输入JSON的格子直接重合。
尚需：官方参考轨迹校准、毒药有目标场景、英雄/援军/陷阱/更多法术覆盖，
以及高吞吐原生执行和进程内清理。旧段落中的“未提取HP”等限制已被本节取代。

严格复原审计
------------
execution-boundary-audit.json 增加了实际原版入口执行计数和代码字节比对：
一场闪电进攻记录820次tick、205次combat update、20次下兵、1次施法、119次
生命值处理入口；所观察入口的256字节均匹配DT_INIT后的恢复镜像。
这证明调用了原版指令，不证明运行环境或官方对局等价。

render-resource-probe.json 是原版渲染资源逆向的第一步：612个SCTX资源通过
原版签名识别与元数据结构校验，修改签名的负对照被拒绝，部分原版纹理构造
函数已调用返回。尚未解码像素、还原SC6动画或输出官方绘制结果。
网页已在标题中明确标记为示意回放，不能把它当作原版画面。

strict-fidelity-audit.json 记录当前欠缺的独立证据，包括同版本官方参考轨迹、
热更新配置、完整运行环境，以及每次矩阵执行尚未绑定源代码/检查点哈希的
缓存来源问题。数值检查只能支持“与这份APK内置资源及当前原版执行一致”，
不应扩展为“所有数值都与线上官方严格一致”。
