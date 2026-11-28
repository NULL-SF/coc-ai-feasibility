# 模型权重单独发布

源码Git提交不包含.pt。将以下文件作为GitHub Release附件上传；下载后放到`releases/corrected-v2-20261129/checkpoints/`。本地待上传目录已保留这两个文件，且被.gitignore排除。

| 文件 | 字节 | SHA256 |
|---|---:|---|
| policy.pt | 29694579 | `00564dd0ce460ad319deada1d14c3da8e6906eef3e2bcf3ff48ee50018ecd964` |
| training-final.pt | 29696459 | `b7c1f5cc7cbca199e48d000ad1e6b7933a0eae00e5a366a154e42107d752e34d` |

完整模型压缩包 `model-weights.tar.gz` 同时保存两份检查点和配置。模拟器与 Android 环境另存附件，见 [恢复说明](docs/SIMULATOR_AND_MODEL_ARCHIVE.md)。
