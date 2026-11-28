> 技术与实验档案：本文可能含历史方案。当前交付规范以 [架构入口](ARCHITECTURE.md) 为准。

> 全本配置验收：当前支持固定版本全部 1—18 本，真实浏览器已逐本生成；18 本进攻部队、法术、自备器械、防守援军和守护者配置完成原版保存往返。详见 FULL_CONFIGURATION.md 和 all-townhalls-browser-verification.json。

> 配置页现采用满攻满防规则；旧的手动等级/JSON 援军表单已替换为配队控件。启动进度等待、未保存保护和原版布阵往返见 [FULL_CONFIGURATION.md](FULL_CONFIGURATION.md) 及最新 defense-configuration-browser-verification.json。

> 后续用户报告又复现了布阵跨页面 Invalid pointer lifecycle，说明本轮原有通过集未覆盖全部实际流程。已补输入 token 隔离、遗留指针取消、旧画面拒绝及原版窗口再次进入验收，详见 ORIGINAL_LAYOUT_EDITOR.md。

# 前端回归验收（2026-11-14）

对象为当前 8766 的战斗、原版布阵和防守配置页面。真实 Chromium + Playwright，经 HTTP 调用实际 Android 原版组件；网络故障由浏览器路由/离线模式注入。人工限速不是用户整条 VSCode SSH 链路实测。没有据此宣称不存在未知 bug 或原版全部机制已验证。

## 本轮修复

1. 战斗创建失败时停止视频后未恢复：重新读取权威状态与实际场景，重连画面，不重放不确定的创建请求。
2. 布阵创建失败后保留已终止的 streamAbort，阻止自动重连：清除已终止会话标记，保留有效编辑会话。
3. 配置初次加载时按钮可访问空 report：加载/提交期间禁用控件，空状态不提交操作，完成后按有效对象恢复。
4. 窄屏配置诊断文本和工具栏溢出：长文本换行，工具按钮允许折行。
5. 布阵视频解码器已关闭时再次 close 抛错，阻止兼容恢复：安全释放已关闭解码器。
6. 布阵失焦时缺少指针取消：发送原版 cancel 并释放捕获，避免留住拖动。
7. 全量战斗导出原先打开 JSON 查看标签；大轨迹可能占用大量浏览器内存：改为直接下载文件，并验证导出场景、逐步帧和命令内容。

以上均为前端/传输壳修改，没有替换战斗、移动、技能或布阵合法性规则。

## 验收范围与证据

| 范围 | 用例 | android-runtime 报告 |
|---|---|---|
| 相机 | 26 次按钮缩放、拖动、旧对局高 revision、延迟成功/失败响应不覆盖新状态 | camera-episode-reset-verification.json |
| 相机网络错误 | 请求执行前后丢失响应、读取失败、重连同步、禁止自动重复 POST、默认全景禁滚轮误触 | camera-connection-recovery-verification.json |
| 原版输入 | 选择不推进逻辑、部队栏拖动、全景拖动不下兵、细节平移、长按与松手停止 | original-controls-browser.json |
| 战斗操作 | 兵种、3 名英雄部署/技能、2 种法术、器械部署/卸载、释放 5 援兵、单步/120步/播放暂停 | frontend-combat-actions.json |
| 布阵 | 拖动、原版保存确认、常驻重载、取消、非法输入不重置会话 | original-layout-editor-verification.json |
| 布阵模式 | 空气炮、连弩、地狱塔、骷髅陷阱及原版英雄交换保存 | original-layout-modes-verification.json |
| 配置 | 越级拒绝、英雄等级、指定援兵、随机草稿、加载后完整配置保持 | defense-configuration-browser-verification.json |
| 下载/载入 | 配置与布阵下载逐字段一致、满级草稿、不合法援兵 JSON、布阵显式载入战斗 | frontend-exports-verification.json |
| 兼容/故障 | 两页创建失败后继续出帧、加载前点击、解码器已关闭、视频不可用回退、离线重连、失焦取消 | frontend-error-verification.json |
| HTTP 边界 | 异常方法前缀返回 JSON、业务未执行、只允许明确未分派请求重试一次、HTML/业务失败不重放 | http-boundary-verification.json |
| 结算 | 完整 11 本战斗 6332 状态帧同原版组件参考一致、原版结算实际视频显示 | settlement-audit/browser-verification.json |
| 受限网络 | 实际下兵、播放时缩放拖动、视频/兼容回退、全量状态前缀一致 | remote-interaction-verification.json |

战斗/配置/布阵分别测试 390、768、约 1500–1600 像素宽度；战斗全屏进入/退出保留状态。保留已移除 JPEG 手动选项的产品决定；只在内部测试强制触发兼容回退。

## 测试前数据

用户配置与全部请求导出的战斗记录备份在 `android-runtime/frontend-audit/scenario.json.gz`、`export.json.gz`。后者在暂停前请求，反映导出时刻的轨迹，不是可恢复的 native 内存 checkpoint。测试结束恢复原配置并暂停在新战斗 tick 0，不声称恢复旧 native 进度。

错误修复前报告保存为 `frontend-audit/errors-before.json` 和 `decoder-before.json`；不能把这些失败证据混入当前通过报告。当前结果与前端源码哈希另存 `frontend-audit/summary.json`。

本次人工限速的平均显示约 33.0 FPS，帧间隔 P95 65.9 ms、最大约 466.5 ms；通过的是交互正确性与状态保持，不能解读为全程稳定 60 FPS。

## 进攻/防守配置专项复核（2026-11-14）

新增 `verify_configuration_ui_matrix.py`：1～18 本逐个生成并通过真实输入框保存，验证未保存禁用载入/导出、跨本切回仍保护草稿、失败保存保留输入并可重试、战斗/布阵 HTML 错误恢复。17/18 本另点击多档塔远程/速射模式，检查火焰喷射器 90° 步长及最大 270° 朝向。无浏览器脚本异常。

发现并修复：配置字段和结构错误被忽略、满配导入允许禁用英雄/并行等级覆盖、多档塔模式入口遗漏；方向控件的最大角度现在跟随原版步长。模式资格读取原表 `AltAttackMode` / `GearUpBuilding`，不把需要改装上下文的对象直接开放。

新增接口、配置目录与原版回读报告集中在 `android-runtime/configuration-audit/`；规则与验证范围见 [FULL_CONFIGURATION.md](FULL_CONFIGURATION.md)。本地浏览器/服务验收不等同于用户笔记本与 VSCode 转发链路的直接验收。

## 本数与布阵会话交接回归

用户实际复现：主页面选择 6 本后点击“原版布阵”，看到上一次的 12 本布阵。前面的接口/表单验收没有覆盖这条直接链接路径：下拉选择、已加载战斗和独立布阵会话并不是同一状态。

已修复：主页面布阵入口先按所选本数生成并载入编辑会话，成功后携会话 ID 跳转；配兵链接也携带所选本数。当前战斗/布阵明确显示实际本数。主页面创建读取最新服务器配置，不再复用其他标签页更新之前的旧 `chosen`；失败保留用户所选本数，另显示仍在运行的旧战场本数。

编辑页绑定指定会话。被其他页面替换时停止展示和交互；导出与视角请求也带会话 ID，服务端在锁内拒绝过期请求。编辑页的配置链接指向已提交布阵，而非旧战斗。尚未原版 Save/Cancel 的布阵明确拒绝导出，不回退到别的阵型。

`verify_configuration_handoff.py` 复现旧编辑器 12 本、主页面选 6 本不点创建即进布阵、原版 Save、导出和载入战斗，并核对原版序列化大本营等级为 6。本轮还覆盖配兵中转、多页面会话替换、失败、重复点击、外部切本和最新配队保持。`android-runtime/handoff-audit/` 存本轮报告与备份；随后重新跑了 11/18 本原版布阵保存往返、1～18 本表单和前端错误恢复。

原版战斗、命令、输入分发、载入与步进模块与修复前源码审计哈希一致，见 `original-code-integrity.json`。修改仅在网页导航、宿主元数据与请求会话校验，不修改原版判定。

## 布阵画面与放置反馈回归（2026-11-14）

本次实际复现并修复：选择窗口原版背景层偏移造成透底、原版放置控制器漏更新造成禁放仍绿、原版临时警告漏更新造成残留。修复在编辑器宿主接线；没有网页红色覆盖层、替换贴图或手写放置判定。

`verify_editor_visual_fidelity.py` 检查 6/11/18 本三类对象的 13 次放置反馈检查（含同尺寸可交换的绿色状态），结合原版状态/RGB 回读与浏览器截图；检查全幅背景、布局槽/标签切换、警告消退和取消恢复。`verify_original_layout_editor.py` 的原版保存/重进/取消/重载与 `verify_editor_input_recovery.py` 的失联/过期输入/丢包恢复另行通过。证据集中在 `android-runtime/editor-fidelity-audit/`，不是全功能或官方客户端逐像素认证。

用户追问后继续查到：城墙/侦察按钮状态变化，但对象视图未过滤。修复了编辑器创建时原版布局初始化命令漏执行的问题，见 `ORIGINAL_LAYOUT_EDITOR.md`。新增 `verify_editor_transitions.py` 的 27 个实际截帧检查，结合原版隐藏/可见状态、草稿坐标、窗口回收和背景范围验证；没有将正常原版绿色底座/阴影作为“残影”自行擦除。证据：`android-runtime/editor-transition-audit/verification.json`。

### 2026-11-14 布阵画面静默停滞恢复

用户再次报告卡死时，8766 和 Android 进程仍存活，编辑会话无错误，实测原生帧修订持续增加，VP8/JPEG 均正常返回新帧。尚不能确认用户本地的具体故障原因。发现浏览器仅在流读取或解码抛错时重连，无法恢复不抛错的静默停滞。

`frontend/editor.js` 现检测可见页面连续 6 秒没有成功绘制画面，重建展示连接；VP8 停滞切换已有 JPEG 兼容流。后台页面和场景创建期间不触发，不重放任何输入，也不改引擎与状态采集。HTML 已更新脚本版本。

`native-engine-research/verify_editor_stream_recovery.py` 实际浏览器验证正常 VP8、模拟静默解码器、模拟连接一直等待三种情形，后两者均恢复新帧，无浏览器异常；测试模拟输入绑定避免抢占用户输入会话。证据：`android-runtime/editor-stream-recovery-audit/verification.json`。这仅验证展示恢复，不能证明所有原版界面交互均正常。

2026-11-15 用户确认现象是整个画面停止刷新。追加已正常播放后再模拟解码器停止输出、连接停止返回数据两项测试，均在停帧约 6–7 秒后自动切到 JPEG 并持续输出新帧；与原有三项共五项通过，浏览器异常为零。证据仍为上述 verification.json。未获得用户本地故障现场，具体根因尚未确认。

### 2026-11-15 阵型槽窗口：在线战争入口遗留过渡

用户补充截图为 Layout Editor，选中 Home Village 第二个空槽。直接在现存会话实测，帧持续更新，但原版 ActionButton(type=12, Cancel) 被 transition=4 的原生门控拒绝，并非按钮 disabled。完整复现：干净会话 transition=1 → Cancel → War Base → Edit layout → `d36930` 的 `d3696b` 调 `bf8ff0(4)`，继而构造 `10168c0` 命令交给 `c1f340`。离线宿主不运行该服务器响应链，过渡滞留；随后点击 Home Village 和空槽仍留在 transition=4。原版通用按钮 `a45d05..a45d11` 要求 transition=1。用户截图不能证明其之前一定走了此路径，但这是已复现的实际故障。

此前视频恢复测试不能覆盖这种原版交互阻塞。按当前主线暂不支持战争模式的约束，现由宿主在触摸入队前检查原版 War Base 标签的实际 native bounds（原版 LayoutsWindow view+1b8 的 tab vector 第二项，经 `10d8710` 获取），拒绝该未支持入口并明确提示原因。没有修改 native transition、伪造服务器响应、重写官方布阵规则或更改 libg.so。此处是宿主能力边界，不宣称是官方逻辑。

部署重启前保留主战场和编辑器已提交配置，重启后均恢复原 6 本。`verify_editor_slot_window.py` 验证战争入口拒绝后，空槽仍能原版进入/取消、已有槽仍能进入/取消、持续收到更新帧，最终导出的 layout 与测试前完全一致，共 6 个检查状态通过。入口限制不是战争流程的实现。证据在 `android-runtime/editor-slot-window-audit/verification.json` 和 `transition-reproduction.json`。

### 2026-11-15 原版阵型窗口 X 的宿主退出衔接

复现：LayoutsWindow 点击右上角 X 后，原版窗口被移除，GameMode editing=false，但隔离宿主仍调度 HUD mode=4，网页停留 editor.html，出现村庄底图、残留编辑工具栏和空库存。它不等于正确返回完整客户端主村庄。

修复：`LayoutSession.state()` 在已就绪、无错误、原版 editing=false 时读取原版窗口列表；LayoutsWindow 已真正移除才报告 `editor_closed`。浏览器收到当前会话的已关闭状态后退出 editor.html，使用 replace 返回 original.html。这是明确的宿主页面衔接，不是声称官方 X 导航到网页，不伪造编辑状态、修改 HUD 模式或自动把编辑阵型提交到主战场。创建过程中、编辑中及 Cancel 返回仍有 LayoutsWindow 时均不退出。已关闭会话的旧链接也返回主页。

`native-engine-research/verify_editor_close.py` 实际浏览器七项通过：Cancel 留在原版阵型窗口、X 返回战斗主页、主战场配置不变、编辑器已保存布局不变、重开已关闭链接正常退出、主页重新进入创建新编辑会话、重入后 Cancel 仍保留阵型窗口。浏览器异常为零。证据：`android-runtime/editor-close-audit/verification.json`，修复前后截图同目录。服务更新前保留并恢复双方配置，测试最终留在 6 本已提交阵型窗口。

### 2026-11-15 当前攻防配置与布阵自动对应

交互规则更新：同本数进入布阵直接读取当前场景，不调用 full_configuration 重建；相同本数的攻防配置页也直接载入当前 JSON 并检查。原版 Save 提交后自动调用 `editor/sync`，真实配置变化才重建当前战斗。Cancel、X 和返回页面遇到无变化配置为 no-op；未提交草稿不参与同步。X/返回按钮等待同步完成，不再要求手动点击载入战斗。

原版 serializer 会补 units=[]、unit_prod、默认 attack_mode/aim_angle、各槽草稿字段，不能直接做 JSON 相等判断。编辑器入场保存原版完整布局基线，同步时只将原版当前提交相对于基线的实际差异合入输入配置，再走结构和数量/本数检查。排除资源生产时钟及防守英雄草稿字段；实际已提交模式、朝向、坐标、英雄配置改动仍保留。同步绑定源 battle_id，冲突时保留导出并拒绝覆盖新战场。首次或跨本资源准备可能较久，sync 使用与 create 相同的 150 秒请求上限；同步期间显示明确状态，暂停输入及视频停滞恢复计时。

实测 `verify_editor_configuration_sync.py` 七项通过：相同本数入口不重建配置、无变化 Cancel 不重启、移动大本营到(9,37)并原版 Save 自动更新当前布局且配队不变、移动草稿后 Cancel 不覆盖及不重启、X 返回已同步战场、重新进入保留保存坐标及自定义17个野蛮人、新战场改为19人后旧编辑器同步被拒绝。该轮从未经原版序列化补全的原始场景开始，避免被规范化样本掩盖 no-op 问题。测试结束恢复用户6本150人原配置。浏览器异常为零。

`verify_editor_close.py` 七项退出回归仍通过；攻防两个配置入口的 scenario 与当前配置逐字段完全相同检查通过。证据：`android-runtime/editor-sync-audit/verification.json`、`configuration-pages.json`、`android-runtime/editor-close-audit/verification.json`。同步与页面导航均为宿主衔接，原版保存/取消和战斗规则没有改写。本节替代此前“保存始终不改变主战场”的旧交互说明。

### 2026-11-15 独立进攻/防守本数档位

主页面与配置页均增加独立进攻本数和防守本数，范围由固定版本目录提供（各1—18，共324种配对）。full_configuration 按进攻档位生成部队、法术、英雄、装备及进攻城堡容量；按防守档位生成建筑/陷阱存量、最高等级、英雄殿堂/驻守英雄、防守城堡容量和守护者。仅改变进攻档位保留防守布阵；仅改变防守档位保留合法进攻配队。布阵读取防守侧原版头像与村庄，同时保留进攻档位，保存及返回沿用已接入的自动同步。配置及状态明确携带两方本数。

`verify_two_townhalls.py --matrix-only`：324对配置全部通过；额外拒绝两侧英雄超上限、防守多建筑，并核对单侧变更保留另一侧。`--browser-only`：11攻→6防、6攻→11防两组原版引擎/真实浏览器通过，覆盖独立选择、配置页两套英雄/援军目录、真实保存配队、配置页只变更一侧、原版布阵数量、原版进攻库存英雄等级、原版防守头像 hero_upgrade，以及进出布阵保留档位。另测高防不能解锁进攻英雄、高攻不能解锁防守守护者、两侧援军容量独立、进攻装备按进攻目录而非防守目录校验。浏览器异常0。证据：`android-runtime/two-townhalls-audit/{matrix,browser,selection-checks}.json`。

原版保存自动同步七项回归亦通过。测试最终恢复用户原6攻/6防、100野蛮人+50弓箭手配置；未修改战斗算法、官方数据或原生二进制。全部配对配置检查不等于324场完整战斗逐帧对照。

### 2026-11-15 配兵页重整与回归

`verify_configuration_ui.py` 使用真实 Chromium、HTTP 服务与原版 Android 战场/布阵组件，验证：四类切换及键盘导航、中英文搜索/已选过滤、整数与人口约束、英雄/装备约束、独立攻防援军容量、未保存保护、更新本数保留另一方配置、重新读取当前战场、重复提交、保存/应用失败后重试、下载字段一致、实际应用和原版布阵往返、过期页面拒绝覆盖、错误链接恢复。覆盖 320、390、820、1280、1600 五种宽度的四类面板，以及 1—18 本的四类目录。注入故障与真实原版调用分开记录；结果及截图保存在 `android-runtime/configuration-ui-audit/`。脚本结束恢复测试前保留的主场景与编辑器已提交场景。

本轮实际修复：未出战英雄装备误提交；页面缺少即时容量校验；本数切换或重读丢失草稿；旧页面覆盖新战场；显式重读仍采用旧 URL 本数；新独立 CSS 在服务目录未发布。没有修改战斗算法。通过的用例界定本轮验证范围，不代表全部原版机制或所有未知界面问题已获认证。

### 配置改为一次保存

配置页现只有“保存配置”，原有先保存草稿、再应用的浏览器按钮流程已被替代；上节 `verify_configuration_ui.py` 的旧按钮选择器是当时验收记录。当前回归使用 `verify_configuration_save.py`：真实 Chromium、HTTP、配置校验及文件存储，使用替身引擎避免改动用户当前战斗。覆盖持久化及重开、单次保存、错误保留、重复点击、过期页面、自动本数切换、建筑模式、撤销、丢失响应、四种屏宽、创建下一场读取保存值、进入布阵前自动保存；完整结果与截图在 `android-runtime/configuration-save-audit/`。原版引擎/布阵机制沿用独立验证，不把替身测试称为原版战斗验证。

### 2026-11-15 全按钮真实引擎复查

当前验收见 [BUTTON_AUDIT.md](BUTTON_AUDIT.md)，机器可读报告在 `android-runtime/full-button-audit/verification.json`。`button_audit_server.py` 启动独立 Android 场景和临时配置文件；`verify_all_buttons.py` 依次运行 configuration/editor/editor_extras/editor_view/combat/combat_extras/faults，避免同一编辑会话的测试互相接管。另运行全部英雄装备选项、原版模式/更换英雄、输入丢包恢复及前端错误恢复。这里的原版场景均是真实组件，未替换引擎。

本轮还修复：编辑入口的阶段/耗时反馈与重复点击、编辑器读取持久配置、原版 Save/Cancel 只保存而不重建当前战斗、配置页从原版导出进入时的假未保存状态、战斗首次卡片选择缺少范围纹理、调试选择器、全屏内退出、终局按钮及账号主页边界提示。War 服务器切场与原版账号主页仍未实现，不列为功能通过。

生产检查使用 `verify_production_button_smoke.py`，先保护任何用户正在编辑的会话，再验证原生卡片、配置非法输入、真实打开/取消/关闭和存储/当前战斗不变；结果单列 `production.json`。
