当前补充：datasets/base-layouts/raw已纳入Git（重复ZIP除外），datasets/benchmark保存固定实验清单，simulator/src保存可重编译宿主源码。以DATASET_BUILD.md和SIMULATOR_BUILD.md为当前数据/构建规范。

# 目录边界

| 目录 | 身份 | GitHub默认上传 |
|---|---|---|
| `releases/corrected-v2-20261129/` | 唯一最终交付源码、接口、配置和审计；权重单列 | 源码/配置/精选证据上传；权重作为附件 |
| `releases/current` | 指向上述版本的相对符号链接 | 上传链接 |
| `docs/DELIVERY.md`、`CHANGELOG.md`、`EXPERIMENT_RESULTS.md`、`FACTUAL_CORRECTIONS.md` | 当前权威文档 | 上传 |
| `docs/history/` | 历史文档与原始试错台账；不代表最终启用 | 上传文档，不上传原始聊天 |
| 根目录`training/`、`coc_battle/`、`native-engine-research/` | 研究工作区，含被放弃的架构 | 不作为交付源码重复上传；本地保留 |
| `runs/` | 全量实验、指标、轨迹、权重、诊断和聊天审计 | 不整体上传；精选证据已摘出 |
| `archive/` | 旧项目与退休研究入口 | 本地保留 |
| `frontend/`、`visualization/`、`tools/` | 辅助展示/工具，区别于最终策略源码 | 仅整理后的辅助目录上传；动态训练数据不上传 |
| `android-runtime/`、`apk-samples/` | APK、原生库、宿主及资源环境 | 不上传，按外部依赖配置 |
| `.venv/`、`.cache/` | 本机依赖和缓存 | 不上传 |
| `github-ready/` | 生成的GitHub待上传独立仓库目录 | 进入该目录审阅和上传，不能把整个本机工作目录直接git add |

不删除历史结果、不把研究文件移动进最终源码；通过独立导出避免实验残留混入交付。
