# Push-T 多物体泛化与 TAMP 交付包（`unified_v36`）

本目录包含表现最优的多物体 Push-T 闭环控制与 TAMP 系统（`unified_v36`）所需的**全部源代码、12 组完整 DP3+ 策略集成权重、PointWorld 4A 安全盾微调权重（`delta-4a`）、封存种子清单、完整评测报告与 243 项单元测试**。

## 一、核心评测表现（A800 实测，全程 0 仿真报错）

| 评测分组 | `unified_v36`（正式交付版） |
|---|---:|
| **正常多物体总计（176 场）** | **163/176（92.6%）**（`n2` 92.0% / `n3` 93.2% / 零样本 90.6%） |
| **随机多物体开发组（96 场）** | **91/96（94.8%，扰动 18）**（4/4 分组全部 ≥ 91.7%） |
| **盲测：60 场封存完全随机双物体** | **55/60（91.7%，扰动 4）** |
| **盲测总计（116 场）** | **102/116（87.9%）**（纯几何三物体盲测 21/24 = **87.5%**） |
| **全部随机多物体合并（212 场）** | **193/212（91.0%）** |
| **全部多物体总计（388 场）** | **356/388（91.8%，历史最高）** |
| **单物体全随机零回归（240 场）** | **223/240（92.9%）**（未见形 65/72 = 90.3%） |

## 二、目录结构

- `source/pointworld_dp3/`：完整源码与 243 项单元测试
  - `tamp_planner.py`：依赖图构建、Tarjan SCC 破环、暂存位姿规划与主动 Pick-and-Place 触发
  - `contact_escaper.py`：实机物理顶部夹取高净空飞越搬运（`z_carry=0.848/0.818` + 18 步 PD 稳态驻留 + 防低空摆臂）与斜腕后沿拉回
  - `multi_object.py`：`unified_v36` 多物体闭环控制器
  - `safety_shield.py`、`subgoal_planner.py`、`features.py`、`policy.py`、`rollout.py`、`train.py`、`train_bystander_r6.py`
  - `test_*.py`：全部单元测试模块（243/243 通过）
- `policies/`：完整策略权重（全部与 `manifest.json` 逐字节 SHA256 核验一致）
  - 通用集成（6 组）：`G-fullrand-clean-r2`、`G-fullrand-clean`、`G-merged-r1`、`G-v3-r0`、`G-v4-r0`、`G-v4-r1`
  - 三角形与台边增强（3 组）：`G-triangle-fullrand-r3`、`G-multi-edge-r4a`、`G-multi-edge-r4b`
  - 旁物感知增强（3 组）：`G-bystander-r5b`、`G-bystander-r6a`、`G-bystander-r6b`
  - 4A 安全盾微调头（1 组）：`delta-4a/best.pt`（43.7 MB）
- `reports/`：完整评测 JSON 报告、训练报告及封存种子清单 `unrestricted-two-object-seeds.json`
- `manifest.json`：全部本地权重、封存种子清单与外部大底座的精确 SHA256 与字节大小清单

## 三、策略路由配方（`unified_v36`）

- `--policy`（通用推运）：`G-fullrand-clean-r2,G-fullrand-clean,G-merged-r1,G-v3-r0,G-v4-r0,G-v4-r1`
- `--edge-policy`（近台边/全随机）：`G-multi-edge-r4a,G-multi-edge-r4b,G-fullrand-clean-r2,G-merged-r1,G-v4-r0,G-v4-r1`
- `--triangle-policy`（三角形专项）：`G-triangle-fullrand-r3,G-multi-edge-r4a,G-merged-r1,G-v3-r0,G-triangle-fullrand-r3,G-v4-r1`
- `--bystander-policy`（近旁物/拥挤场景）：`G-bystander-r6a,G-bystander-r6b,G-bystander-r5b,G-multi-edge-r4a,G-fullrand-clean-r2,G-merged-r1`

## 四、关于 PointWorld 4A 基础底座（`base-4a`）

- **纯几何模式（不启用 `--shield-4a`）**：完全不依赖 `base-4a`，仅使用本包内 12 组 DP3+ 权重即可直接运行（`v36` 实测 `multi-normal-n2-core-geo` 95.8%、`multi-normal-n3-core-geo` 91.7%、`multi-random-n3-core-geo` 95.8%、盲测 `multi-random-n3-indep-geo` 87.5%）。
- **4A 安全盾模式（启用 `--shield-4a`）**：除本包已含的 `policies/delta-4a/best.pt` 外，还需挂载服务器上的共享 PointWorld 4A 预训练大底座（约 13.0 GB，未重复拷贝进本交付包）：
  - A800 路径：`/essfs100/home/yangzhenjie/pointworld-robotwin/checkpoints/large-droid+behavior/model-best.pt`
  - SHA256：`bb7a5b0d717b79363c75751531c2416b099b8fca28b2f799ff49ace7123af787`

## 五、快速运行与验证命令

### 1. 运行本交付包内的 243 项单元测试
```bash
PYTHONPATH=./source python -m unittest discover -s source/pointworld_dp3 -p "test_*.py"
```

### 2. 运行单场多物体闭环仿真（以 `unified_v36` 为例，在已配置 RoboTwin + SAPIEN 的 Linux GPU 宿主机上）
```bash
PYTHONPATH=./source:$PYTHONPATH python -u -m pointworld_dp3.multi_object \
  --controller-preset unified_v36 \
  --n-objects 3 --full-random --use-subgoal \
  --policy policies/G-fullrand-clean-r2/best.pt,policies/G-fullrand-clean/best.pt,policies/G-merged-r1/best.pt,policies/G-v3-r0/best.pt,policies/G-v4-r0/best.pt,policies/G-v4-r1/best.pt \
  --edge-policy policies/G-multi-edge-r4a/best.pt,policies/G-multi-edge-r4b/best.pt,policies/G-fullrand-clean-r2/best.pt,policies/G-merged-r1/best.pt,policies/G-v4-r0/best.pt,policies/G-v4-r1/best.pt \
  --triangle-policy policies/G-triangle-fullrand-r3/best.pt,policies/G-multi-edge-r4a/best.pt,policies/G-merged-r1/best.pt,policies/G-v3-r0/best.pt,policies/G-triangle-fullrand-r3/best.pt,policies/G-v4-r1/best.pt \
  --bystander-policy policies/G-bystander-r6a/best.pt,policies/G-bystander-r6b/best.pt,policies/G-bystander-r5b/best.pt,policies/G-multi-edge-r4a/best.pt,policies/G-fullrand-clean-r2/best.pt,policies/G-merged-r1/best.pt \
  --seeds 88203012 --output ./demo_out
```
（如需启用 4A 安全盾，追加 `--shield-4a --checkpoint-4a <path-to-base-4a> --delta-4a policies/delta-4a/best.pt`。）
