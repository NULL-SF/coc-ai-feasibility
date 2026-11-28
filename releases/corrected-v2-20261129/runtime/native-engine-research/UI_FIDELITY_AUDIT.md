# UI fidelity audit — 2026-11-13

User requirement: reproduce the original code/logic; no invented UI appearance
or game behavior to conceal missing initialization or lifecycle work.

## Confirmed implementation boundaries

- Combat execution and manual input use original libg entry points. Current
  transient messages, placement mask geometry and shaders are native.
- Their integration is a host reconstruction of selected application-loop
  children, not execution of the complete original app loop. In particular,
  `Battle.run_presentation` uses a host-chosen 50 ms paused pump, and wall-clock
  dispatch from `Battle.image`. This scheduling has not been proven identical
  to the complete official application.
- `Battle.camera` computes a custom overview fit for the 48-tile map, clamps
  requested zoom to 0.1..3, and `maintainCamera` pins that pose after native
  updates. The setter is native; this fit/pinning policy is host code. It was
  added for the requested whole-map research view, not recovered as the
  official camera policy.
- Popup vector housekeeping reimplements an identified inlined section of
  the original HUD root. It is not a call to the complete original HUD update.
- Native state regression (881 + 6,332 frames) compares isolated native
  component traces. It does not establish complete official UI equivalence.

## Current screenshot defects / unresolved evidence

Captured production frame: `/tmp/coc-audit-frame.jpg` (8766).

- The upper-left arrow/button and its label are partly offscreen. Its exact
  native export and callback have not yet been identified. Do not confidently
  label it a home or town-hall navigation control from appearance alone.
- There are hard vertical black cuts at the scenery edges and discontinuous
  water/background polygons at the left edge. The defects already exist in
  `/api/frame.jpg`, before browser canvas drawing or VSCode forwarding.
- These are not accepted as correct official visuals. The custom overview
  camera is a plausible contributor, but camera range, backdrop coverage,
  viewport initialization and HUD layout still require native-call evidence.
  No root cause has been established yet.

Do not hide these issues by repainting/tiling the background, cropping out the
button, inventing its label, forcing visibility flags, or changing opacity.
Next work must identify original HUD layout/viewport calls and original camera
bounds/background initialization, then verify native frames at controlled poses.

## Corrections verified after this audit

- Read-only native display-tree traversal identified visible contextual building
  buttons at offscreen bounds around (-58,-57)..(57,57), including a native
  TextField containing `Hero Hall`. The panel is HUD owner +0x130. Original
  HUD update calls `0x88e4b0` at `0x895d83..0x895d90`. Invoking that whole
  original function hides the panel in combat without writing visibility flags.
  It is now included in `updateCombatHud`.
- The host overview had requested zoom ~0.2976, then overwritten the native
  camera correction after every update. A native controller update corrected
  it and eliminated the exposed scenery mesh edges. The minimum is determined
  by the native controller; it is not a new fixed zoom constant.
- Removed camera pinning and the writes that restored its out-of-bounds pose.
  Native pose requests now pass through original `0x8f0cd0` with positive
  16 ms presentation delta after original `0x1091ec0`. Zero delta is invalid
  in this original controller and is never used in production. Simulation
  ticks are not advanced by a camera request.
- The host fit action remains a requested framing calculation, subject to
  original camera limits. Its UI now says “最广视角”, because the native
  minimum need not fit the entire map into one image. Browser gesture batching,
  view transmission and paused presentation scheduling remain host adapters.
- `native-camera-context-verification.json` tests fit, shrinking below the
  native minimum, zooming, extreme panning, contextual-panel state, unchanged
  combat observations during camera operations, and stable zoom through 30
  original logic ticks with all snapshots retained.
- `native-camera-context-fixed.jpg` is actual native output. For rows 100..549,
  the old rightmost column contained 450 near-black pixels and the old leftmost
  column 178; the corrected output has zero in both columns. This corroborates
  the disappearance of the large exposed black borders; it is not a claim of
  complete official-client pixel equivalence.

## 2026-11-14 当前补充

原版 3D shader 特性注册、游戏材质工厂、模型资源和 LOD 路径及动画任务完成流程已补接，默认英雄本体已通过实际 GPU 像素验收。出处、测试范围和仍未证明的部分见 `../docs/HERO_RENDERING.md`。暂停展示现为持续 20 Hz 宿主泵，原版 view update 使用 0 simulation delta 与实际 real delta；它不是战斗 tick 或输入轮询。应用完整帧循环、20 Hz 调度、HTTP 与浏览器手势适配仍不能宣称完全官方原样。
