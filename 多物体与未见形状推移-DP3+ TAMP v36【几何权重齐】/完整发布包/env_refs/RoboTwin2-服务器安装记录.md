# RoboTwin 2.0 服务器安装记录

日期：2026-11-18（北京时间）。服务器：`inspire-a800-5052`。

环境：`RoboTwin`，Python 3.10.20。
代码：`/essfs100/home/yangzhenjie/RoboTwin`。
Conda 环境：`/essfs100/home/yangzhenjie/miniconda3/envs/RoboTwin`。

## 使用

```bash
ssh inspire-a800-5052
source ~/RoboTwin/activate_robotwin.sh
nvidia-smi
# 选择空闲 GPU；本次验证使用 6 号卡
bash collect_data.sh beat_block_hammer demo_clean 6
```

`demo_clean` 默认采集 50 条轨迹。本次单条验收使用的命令：

```bash
source ~/RoboTwin/activate_robotwin.sh
CUDA_VISIBLE_DEVICES=6 python scripts/collect_data.py beat_block_hammer codex_smoke
```

采集输出：`/essfs100/home/yangzhenjie/robotwin2-setup/smoke-data/codex_smoke/beat_block_hammer/aloha_agilex/data/episode_0000000.hdf5`。
完整日志与版本快照：`/essfs100/home/yangzhenjie/robotwin2-setup`。

## 已通过验证

- A800 上的 CUDA 矩阵运算。
- SAPIEN 无界面光线追踪渲染，图像：`/essfs100/home/yangzhenjie/robotwin2-setup/sapien-headless.png`。
- PyTorch3D 的 CUDA FPS 和 KNN 内核。
- XPolicyLab RGB 图像编解码。
- `beat_block_hammer` / ALOHA AgileX / 干净场景：完整采集 1 条示范，写入并检查 HDF5。
- Python 依赖一致性检查 `pip check`。
- 机器人、物体、背景纹理三类官方资源均通过 SHA256 校验并解压。

## 软件版本

| 软件包 | 版本 |
| --- | --- |
| torch | 2.4.1 |
| torchvision | 0.19.1 |
| numpy | 1.26.4 |
| scipy | 1.10.1 |
| trimesh | 4.4.3 |
| sapien | 3.0.0b1 |
| mplib | 0.2.1 |
| pytorch3d | 0.7.8 |
| nvidia_curobo | 0.7.8 |
| warp-lang | 1.12.0 |
| xpolicylab | 0.0.1 |

编译工具链：CUDA 12.1。环境激活时自动设置 CUDA、NVIDIA Vulkan、开发头文件和 Hugging Face 镜像路径。
PyPI 镜像配置仅保存在本环境的 `pip.conf`。

## 源码提交

- RoboTwin: `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`
- XPolicyLab: `fa431ecd893ee706883e64fe5fe1464ec8cd928d`
- CuRobo: `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`
- PyTorch3D: `75ebeeaea0908c5527e7b1e305fbc7681382db47`

源码使用按需检出。XPolicyLab 已包含核心工具和通信包；CuRobo 使用 RoboTwin 的完整机器人资源。
需要完整策略适配器或 CuRobo 自带示例资源时，展开对应仓库：

```bash
git -C ~/RoboTwin/XPolicyLab sparse-checkout disable
git -C ~/RoboTwin/envs/curobo sparse-checkout disable
```

不同策略的训练依赖按对应策略文档安装。

[官方安装说明](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)
