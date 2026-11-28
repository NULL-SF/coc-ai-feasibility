# 项目数据集

原始数据、来源清单、筛选配方和固定训练划分均纳入本Git项目。

- `base-layouts/raw/`：完整原始快照与补充数据，8,063文件、约413MiB，不含重复ZIP。
- `base-layouts/source-files.json`：逐文件大小及SHA256。
- `base-layouts/curated/`：普通阵型来源筛选记录。
- `benchmark/corrected-v2-catalog.json`：交付训练实际使用的431张场景（367训练/64验证）。
- `benchmark/recipe.json`：固定family/split、排除原因与已声明的历史跨split例外。
- `benchmark/rebuild-differences.json`：6张场景的守护者字段表示变化；原生投影后一致。

构建命令和来源说明见 [DATASET_BUILD](../docs/DATASET_BUILD.md)。数据附件中的原ZIP仅用于原始备份，正常克隆和数据构建不依赖下载它。完整上游CSV等文件属于来源归档，不表示都用于训练。
