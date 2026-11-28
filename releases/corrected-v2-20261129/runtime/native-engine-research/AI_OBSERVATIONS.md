# 逐逻辑步数据接口

当前固定国际服 18.647.5 原版组件每步推进 16 ms。数据采集与画面输出独立：原版 GPU 复制使用有界三缓冲，画面编码线程可以替换尚未编码的旧画面；每一步的观测仍全部保存，不会随画面丢弃。

## Python 消费示例

在项目根目录运行，使用项目 `.venv/bin/python`，将 `native-engine-research` 加入模块路径：

```python
import sys
import time
sys.path.insert(0, 'native-engine-research')
from original_battle_client import OriginalBattleClient

client = OriginalBattleClient('http://127.0.0.1:8766')
while True:
    frames = client.pull(limit=120)
    for frame in frames:
        # step=0 是初始状态，之后每一步都有一份独立完整观测。
        # 在这里将 frame 交给策略或保存到训练轨迹。
        print(frame['step'], frame['native_checksum'])
        if frame['ended']:
            raise SystemExit
    if not frames:
        time.sleep(.005)
```

客户端按游标补取全部状态，慢消费者可以追赶，不会自动跳到最新状态。一次最多 240 步；当前整场数据保留至下一次创建对局。重置产生新的 `battle_id`，旧游标会明确报错，防止混合不同 episode；重置前应取完或导出当前轨迹。`/api/export` 保留完整 JSON 导出。

## 接口

- `GET /api/observations?after=-1&limit=120&battle_id=...`：JSON 完整状态，返回 `frames`、`next_after`、`latest_step`、`has_more`。
- `GET /api/observations.bin?...`：相同状态的紧凑无损二进制。游标及 episode 信息见 `X-Coc-*` 响应头。
- `GET /api/observation-schema`：二进制布局、固定步长、当前 episode 和原版数据名称字典。新生成的单位可能扩展名称字典，示例客户端自动更新。
- `GET /api/state`：当前完整状态。
- `GET /api/view-state`：仅供网页控制栏使用，省略实体列表；不能用它代替 AI 的逐步数据流。
- `POST /api/advance`：暂停时确定性推进指定步数，并可按 offset 提交操作；每步仍采集完整观测。
- `POST /api/enqueue`：播放时提交操作，不等待画面编码。

观测包含原有接口的全部字段：逻辑步、原版时钟、校验值、摧毁率、结束标志、全部已读取实体的 ID/类型/村庄/原版数据 ID/名称/位置/血量/最大血量/血量组件状态，以及部队、法术和英雄库存等级。实体顺序与历史读取器保持一致。这里的“完整”指已实现的观测字段，不表示已经读取原版引擎的每一个内部变量。

`image_step` 表示当前传输图像对应的采集步数；异步显示可能略落后于最新逻辑状态，不应将图像和最新观测默认为同一步。暂停、手动推进、相机操作和战斗结束时等待对应新图像，确保静止页面显示正确。

二进制每帧依次为：8 个 little-endian uint32 头字段、`inventory_count` 个 `<3I` 库存记录、`entity_count` 个 `<Q10i` 实体记录。详细字段由 schema 返回。`native_data_pointer` 只用于原版不可变数据记录的名称关联，不应作为 AI 特征；客户端按数据 ID 解析名称。

## 性能改动的边界

没有跳过原版逻辑步、视图更新、粒子更新、库存读取或校验计算。二进制只是跨进程传输格式；Python 恢复历史观测结构。默认网页以 VP8 视频传输原版 GPU 画面，JPEG 为回退；两者均为有损显示编码，不改变原版资源、1280×720 渲染分辨率、战斗规则或无损 AI 观测。

端到端复测：`.venv/bin/python native-engine-research/verify_lossless_optimization.py`。该验证占用单场服务并重建对局，包含 881 步基线、11 本整场、并行 AI 读取、慢消费者追赶、旧 episode 游标拒绝、相机交互和浏览器画面内容采样。它对照独立慢读取路径的历史轨迹，不是完整签名官方客户端基准。


SSH 观看的端到端复测使用 `.venv/bin/python native-engine-research/verify_remote_frontend.py`：浏览器限速 5 Mbps、延迟 80 ms，AI 消费者在服务器本机运行。它检查整场 6332 个状态、停读补取、拖动/缩放/双指/全屏和 JPEG 回退。该限速模型不等于已经测量用户实际 SSH 网络，也不表示 AI 全量状态可以在 5 Mbps 内实时传回本地；模型训练宜与引擎同机。


当前显式创建复用 resident ART 进程，故 PID 可跨多场保持不变，必须以 `battle_id` 识别 episode。`/api/state` 的 `creation` 返回 `mode`（resident/cold）、本次创建耗时、PID 及原版重置入口/保留图形上下文信息。数据保留边界仍为下一次显式创建；热重建不减少采集字段或逻辑步。

## 原版部署栏与后台动作

原版战斗 UI 已接通，但 AI 仍可直接发结构化原版命令，无需模拟触摸。新增 `siege`（`source: donated/army`、`slot`）、`reinforcement`（data 16000000）、`unload`；原版判断合法性。`/api/original-controls` 按请求读取原版卡片状态，暂不纳入既有逐 tick 二进制 schema。现有逐 tick 字段仍全量保留，未声称涵盖所有技能、装备和宠物内部变量。详见 [ORIGINAL_CONTROLS.md](ORIGINAL_CONTROLS.md)。
