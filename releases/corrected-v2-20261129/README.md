# 交付：完整修正 V2

固定版本：`corrected-v2-20261129`。停止架构试错，不自动启动任何训练。

采用已完成对照的完整修正 V2：244 万参数、递归实体属性编码、3 层全局融合、2 层解码、原版自回归输出头。保留 24 组事实修正及原有合法性规则，包括攻城器械与援军旗帜的首次成功部署互斥、永王自身部署前切换模式、召回与英雄技能等修正。详见 `evidence/correction-matrix.json`。

FP32，关闭 TF32；普通动作推进 1 tick，wait 数量 N 就等待 N tick。训练配置沿用四卡各 32 微批量、推理批量 32、逻辑回放窗口 256。

## 权重与成绩

默认 `checkpoints/policy.pt` 是原训练流程保存的 best.pt（第 960 批、3840 次优化），没有重新训练或另行搜索。固定 64 个验证阵型中 61 个三星，三星率 95.31%，平均 2.953 星，摧毁率 99.22%。同一次训练末段 768～1024 批的九次验证平均三星率为 85.94%。95.31% 是选中检查点的验证成绩，不是长期平均或独立测试成绩，尚未达到 100% 三星。

`checkpoints/training-final.pt` 保留第 1024 批训练终点，供以后明确需要时续训。研究候选、控制 JSON 分支、额外数值编码等未证明收益的改动不纳入本交付。此版本承诺修正 V2 的输入协议，不宣称包含被舍弃的 V3 全部 JSON 输入路线。

## 直接使用

在项目目录 `<PROJECT_ROOT>`：

```bash
.venv/bin/python releases/current/policy.py --device cpu
```

接入已有战斗/配兵流程：

```python
import sys
sys.path.insert(0, '<PROJECT_ROOT>/releases/current')
from policy import load_policy, prepare
model = load_policy('cuda:0')
action, log_probability, _, _ = model.act(prepare(observation))
```

使用原有随机采样方式；不默认改为 greedy。已有诊断显示 greedy 可能反复选择最短等待，不能用它替代训练时的概率执行规则。

## 训练入口（仅供需要时手动使用）

本次交付没有启动新训练。入口固定上述架构和配置；先查看命令：

```bash
.venv/bin/python releases/current/train.py --output runs/corrected-v2-manual --print-command
```

去掉 `--print-command` 才会启动从零训练。续训需显式传入 `--resume releases/current/checkpoints/training-final.pt` 和更大的 `--optimizer-steps` 总预算；默认种子 17 与原检查点一致。GPU 使用 0、1、3、4。

## 交付范围

`runtime/` 固定复制已验证源码，未覆盖项目工作区；`release.json` 记录权重、源码及证据 SHA256。APK、原生运行环境、工具与数据依赖继续使用本机项目资源，链接位置列在清单中，因此这是当前工作机上的可运行交付包。

`evidence/` 保存事实修正审计、原训练配置、末段验证明细和发布检查报告。停止实验的精选记录在 `evidence/experiments-stopped.json`。监控已切回修正 V2 完成训练的历史记录；交付入口为 `releases/current/release.json`。

GitHub准备包说明：原工作机的外部资源链接未随源码导出。先运行仓库根目录 `python tools/setup_delivery_links.py` 配置本地资源；权重见根目录 `MODEL_WEIGHTS.md`。本目录verify.py为不依赖研究轨迹的可分发校验入口；原52观测检查报告保留在evidence中。
