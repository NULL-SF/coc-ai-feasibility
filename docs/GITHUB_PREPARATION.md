# GitHub上传准备

整理及发布日期：2026-11-29。已按用户要求创建[公开仓库](https://github.com/NULL-SF/coc-ai-feasibility)并推送源码、数据与文档。大型附件放在[交付 Release](https://github.com/NULL-SF/coc-ai-feasibility/releases/tag/corrected-v2-20261129)。

## 明确上传哪个目录

在原工作机使用生成的 **`github-ready/`**。它是独立Git仓库，不能将整个原工作目录上传。最终源码是`releases/corrected-v2-20261129/runtime/`；仓库的根目录`training/`、`coc_battle/`、`native-engine-research/`只是指向该源码的相对链接，避免复制实验分支。

本机最终交付目录不移动、不覆盖。GitHub导出仅处理文档中的本机路径、删除外部资源链接、换成无需研究轨迹的校验入口；最终runtime源码逐文件保持相同。生成器为`tools/prepare_github_delivery.py`，已有输出时不会覆盖待审阅工作。

## 上传内容

- 固定交付源码、模型接口、配置和精选审计证据。
- 改动汇总、24组事实修正、实验结果表、曲线图、历史文档与试错台账。
- 配套前端、Python辅助工具与测试源码。它们是辅助研究/运行工具；默认使用交付policy.py，不执行历史实验启动脚本。
- 完整原始数据快照（8,063文件、约413MiB）、筛选配方、固定训练/验证catalog及重建核验记录。重复的上游ZIP另作附件。

普通 Git 不包含全量runs、原始聊天会话、.venv、缓存、APK、libg.so及其他原生二进制、视频和日志；训练需要的原生资源随 Release 附件提供。模型权重不进入普通Git对象；它们在本地准备目录中保留但被忽略，单独作为GitHub Release附件。文件名与SHA256见`MODEL_WEIGHTS.md`。

## 新机器使用

1. 安装Python依赖。`requirements-training.txt`保留实际训练环境版本；原生资源与 Android 开发环境已经另存交付附件，恢复步骤见 [模型与模拟器附件](SIMULATOR_AND_MODEL_ARCHIVE.md)。源码 Git 本身不含这些大型二进制。
2. 将Release权重放到`releases/corrected-v2-20261129/checkpoints/`。
3. `python tools/setup_delivery_links.py --assets-root /path/to/local-assets`：该目录应含android-runtime/、apk-samples/，以及native-engine-research/下的international-18.647.5、libserver、offline-platform、activity-host等资源环境，脚本只配置相对资源链接，不启动训练。
4. `python releases/current/verify.py`检查文件及CPU权重加载。

默认加载GPU不需要训练；新训练只有明确执行`releases/current/train.py`才会启动。旧技术文档里的运行中计划和实验命令不代表当前计划。

## 上传前检查结果

`github-preparation-report.json`是上传前导出快照，记录当时的文件、源代码一致性、权重清单和扫描范围；其中的提交/上传状态及文档哈希对应准备时刻，不是发布状态。当前文件版本以 Git 提交为准。新整理文档和交付目录执行 `git diff --cached --check`；辅助历史工具与原稿保留原始排版。暂存前检查私钥头、常见GitHub/AWS凭据模式、意外APK/原生库/视频和超大文件；扫描结果不等于已选择开源许可证。

用户已授权公开发布。仓库为 NULL-SF/coc-ai-feasibility，交付标签为 corrected-v2-20261129。保留已有第三方来源说明，未额外添加统一许可证。

本地审阅：

```bash
cd github-ready
git status --short
git diff --cached --stat
git diff --cached --check
```

模型、实际模拟器及 Android 整机/SDK/NDK 均单独归档；见 [完整附件清单与恢复](SIMULATOR_AND_MODEL_ARCHIVE.md)。

当前数据与构建规范见 DATASET_BUILD.md、SIMULATOR_BUILD.md；新加入的simulator/src为宿主源码，原版引擎仍来自固定APK。

## 发布核对

17 个 Release 附件共 10,135,400,671 字节，GitHub 返回的大小和 SHA256 均与本地一致；公开性、Release 发布状态及交付标签均已核验。[核对记录](evidence/github-publication-verification.json)记录上传完成时的提交，后续提交仅补充此发布文档与核对记录，不改变冻结交付源码。
