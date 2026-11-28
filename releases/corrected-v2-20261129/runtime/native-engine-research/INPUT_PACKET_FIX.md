# 手动输入积压、切换菜单与视角漂移修复

固定国际服 18.647.5。问题不是 HTTP 缓存：API 和画面流均使用 `Cache-Control: no-store`。本轮定位到三个实际问题。

1. 网页原先用 Promise 链逐个等待 down、play、up 的网络响应。它是宿主传输层，不是原版命令队列。狂点 8 次会积压 16 个输入请求。
2. 原版切换菜单已经设置 closing 标记，但宿主只更新 CombatHUD 子树，漏掉 HUD 根函数中内联的窗口回收，导致旧菜单残留并可能拦截输入。
3. 全图缩放低于原版相机自动更新后的缩放值。一次逻辑推进后，实测同一屏幕点由世界坐标约 `(1,24)` 变成 `(6.9,24.5)`，可进入禁放区，表现为点击失效。

## 实现

网页按原始顺序收集输入，8 毫秒聚合窗口，经 `/api/touch` 的 events 包传输；一个包确认前产生的新事件汇入后续包，不按每个事件的 RTT 排队。没有丢弃普通点击；拖动移入世界区域时按既有全图策略调用原版 cancel。启动战斗与合法世界 up 在同次服务端处理完成。单事件接口继续兼容。

原版平台 setter → Input::update → Stage/GameMode → 原版命令入队/执行链保持。暂停时产生的每个部署仍执行、记录对应逻辑步；一包内只在末尾读取 GPU 画面，省去中间图像的读回/编码，原版逻辑、显示对象更新和全部既有观测字段仍按每步执行/保留。

原版 HUD 根 `8956c0` 尚依赖账号 SDK，不能整体调用。本次从 `895e71..89612e` 恢复 ChangeTroopsWindow 的内联宿主调度：调用原版视图更新、关联窗口通知、移除父容器、虚析构和 memmove，维护原版窗口向量。只处理已确认 vtable `1801180` 的战斗切换菜单，其他账号弹窗没有因此算作支持。窗口选择和技能/攻城规则仍由原版实现。

每次原版相机更新后，通过原版 setter `1091ec0` 和 GameMode 变换 `bf9be0` 保持网页选定视角；相机移动/缩放仍修改这份目标。没有修改原版缩放限制、部署合法性、战斗时钟或伤害规则。这是离线全图查看器的相机策略，不宣称原版手机的默认取景。

## 证据

| 检查 | 结果 |
| --- | --- |
| 80 ms / 5 Mbps，8 次快速点击，旧网页传输 | 16 次输入 HTTP 请求，1581.6 ms 全部确认 |
| 同模型，新批量传输 | 1 次请求含 16 个原始事件，366.1 ms 全部确认；8 条原版部署成功，9 个完整状态保留 |
| 菜单生命周期 | 选项选中后旧菜单移除；第二菜单替换前一个；重建场景清理未关闭菜单 |
| 最新原版轨迹回归 | 低本 881、11 本 6332 个完整 JSON 与二进制状态均等于历史原版慢读取参考 |

报告在 `android-runtime/native-input-burst-before.json`、`native-input-burst-after.json`、`native-input-packet-verification.json`、`original-controls-full-reference.json`，浏览器拖动/选兵/下兵测试在 `original-controls-browser.json`。这些是隔离 Chromium 网络模型与原版组件测试，不是用户真实 SSH 链路测量，也不是独立签名官方客户端对照。确认耗时不等于画面完整显示耗时，不能承诺零延迟。

复测：准备同一份 `th11-original-controls` 初始战场后运行 `verify_native_input_burst_browser.py` 或 `verify_native_controls_browser.py`，通过 COC_TEST_URL 指定隔离服务。原版帧格式与字段范围仍见 AI_OBSERVATIONS.md。

2026-11-13 follow-up: the earlier camera-pinning workaround has been removed.
It restored a requested overview below the native zoom limit and exposed scenery
edges. Pose requests now pass through native camera-controller constraints;
subsequent ticks retain native camera control. See `UI_FIDELITY_AUDIT.md` and
`native-camera-context-verification.json`. The input batching and retained-state
fixes above remain in place.
