# 第一次使用

只需根据目的选一条路线。历史文档和实验脚本可以暂时跳过。

## 1. 先看项目：无需 GPU，无需下载附件

```bash
git clone https://github.com/NULL-SF/coc-ai-feasibility.git
cd coc-ai-feasibility
python3 tools/preview_project.py
```

打开 http://127.0.0.1:8080/showcase/ 。页面包括真实界面截图、模型架构与验证曲线；这是静态展示，不是实时对战。远程机器可使用 SSH 端口转发：`ssh -L 8080:127.0.0.1:8080 user@host`。退出按 Ctrl+C。

## 2. 运行交付模型：下载两个包

支持 Ubuntu/Linux x86_64、Python 3.11；安装依赖见 [环境准备](QUICKSTART.md#环境)。创建 `.venv` 并安装 requirements-training.txt 后，在仓库根目录执行：

```bash
# 已登录 GitHub CLI 时可直接下载；也可在 Release 页面手工下载。
gh release download corrected-v2-20261129 --repo NULL-SF/coc-ai-feasibility \
  --pattern model-weights.tar.gz --pattern simulator-runtime.tar.gz --pattern SHA256SUMS
sha256sum --ignore-missing -c SHA256SUMS
tar -xzf model-weights.tar.gz
tar -xzf simulator-runtime.tar.gz
.venv/bin/python tools/setup_delivery_links.py --assets-root simulator-assets
.venv/bin/python tools/check_delivery_environment.py
.venv/bin/python releases/current/policy.py --device cpu
.venv/bin/python tools/verify_delivery_end_to_end.py
```

前一条检查模型加载；最后一条让模型选配并做前四次战斗决策，随后原版引擎推进到终局，再检查概率回放与一次内存中的学习更新。它是安装验收，不是完整策略评测，也不会覆盖模型。无需 Android、SDK/NDK 或 GPU。

## 3. 继续训练：在路线 2 基础上使用 GPU

```bash
# 先打印命令确认本机设备；去掉 --print-command 才开始训练。
.venv/bin/python releases/current/train.py --output runs/my-training \
  --devices cuda:0 --print-command
```

默认从头训练；恢复训练使用 `--resume` 指向检查点。具体配置、监控和验证见 [训练流程](TRAINING_WORKFLOW.md) 与 [运行指南](QUICKSTART.md)。

## 想操作真实战斗界面？

另下载 Release 的全部五个 Android 分卷，按 [Android 交互界面](QUICKSTART.md#android-交互界面) 恢复、启动 KVM 和服务，然后访问 http://127.0.0.1:8766/ 。这是完整原生界面，与上面的静态展示分开启动。

## 目录只需先认这四个

| 目录 | 用途 |
|---|---|
| releases/current/ | 最终模型、训练入口及冻结源码 |
| datasets/ | 完整数据与固定训练/验证划分 |
| showcase/ | 无依赖项目展示 |
| docs/ | 架构、使用、构建与实验说明 |

原生资源和模型按 Release 附件恢复。构建模拟器、查看历史试错时，再阅读 simulator/ 和 docs/history/。
