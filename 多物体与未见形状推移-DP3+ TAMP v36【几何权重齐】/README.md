# 多物体与未见形状推移-DP3+ TAMP v36【几何权重齐】

**目录编号 Q02** ｜ **权重状态**：几何权重齐（4A安全盾底座可选） ｜ **原来源**：`push-t-multi-tamp-v36-release`

## 1. 任务（目标、输入与输出）

RoboTwin/SAPIEN 多物体与未见形状推移泛化（支持单物体全随机 10 形状、双物体、三物体正常与全随机布局）。DP3+ 依据 RGB-D 注册点云、目标形状点云与本体上下文预测 6 步末端命令，配合几何接触、子目标规划、Tarjan SCC 破环 TAMP 暂存搬运及高净空物理搬放闭环执行。

## 2. 数据（来源、处理及训练/验证/测试划分）

训练与 DAgger 轨迹来源见 Q01 历史档案（含常规、全随机、台边、三角形专项及旁物拥挤轨迹）。本发布包冻结封存评测集：正常多物体 176 场（n2/n3/零样本）、随机开发 96 场、封存全随机双物体 60 场（`unrestricted-two-object-seeds.json`）、三物体独立与留出盲测（总盲测 116 场）及单物体全随机 240 场回归集。

## 3. 方法（基线、对比方案与关键设置）

推荐控制器 `unified_v36`（默认）与高盲测配对基线 `unified_v35`。路由使用 12 组完整 DP3+ 权重分 4 路集成：`--policy`（通用 6 组）、`--edge-policy`（近台边/全随机）、`--triangle-policy`（三角形专项）、`--bystander-policy`（旁物拥挤）。v35 引入依赖图、暂存位姿与主动 Pick-and-Place；v36 改进通道缓冲、暂存评分与高净空飞越搬运（`z_carry=0.848/0.818`+18 步稳态驻留）。纯几何模式直接满性能运行，无需 4A 大底座；包内另附 `delta-4a/best.pt` 可选配合外部 `base-4a` 开启 `--shield-4a`。

## 4. 代码与复现步骤（环境、数据准备、训练与测试）

完整可移植交付包位于 [完整发布包](完整发布包/README.md)（已从总览内各阶段补齐 `teacher-frozen/` 105 个基础模块、`PointWorld-runtime/` 275 个文件及 `env_refs/` 安装文档）。

- **Linux GPU 运行环境**：需配备 NVIDIA GPU（支持 SAPIEN Vulkan 渲染）、`RoboTwin` Conda 环境与仓库（见 [RoboTwin2-服务器安装记录](完整发布包/env_refs/RoboTwin2-%E6%9C%8D%E5%8A%A1%E5%99%A8%E5%AE%89%E8%A3%85%E8%AE%B0%E5%BD%95.md) 及 [新机携带与缺项清单](完整发布包/env_refs/%E6%96%B0%E6%9C%BA%E6%90%BA%E5%B8%A6%E4%B8%8E%E7%BC%BA%E9%A1%B9%E6%B8%85%E5%8D%95.md)）。
- **单元测试**：`PYTHONPATH=./source:./teacher-frozen python -m unittest discover -s source/pointworld_dp3 -p "test_*.py"`（发布清单记录 243/243 通过）。
- **单物体 10 形状**：首次生成 Mesh 执行 `python -m pointworld_dp3.rollout --root ./work_dir --robotwin /path/to/RoboTwin --prepare`，再传 `--spec` 运行 `pointworld_dp3.rollout`。
- **双/三物体泛化（纯几何满性能默认模式）**：在 `完整发布包/` 下执行：
```bash
PYTHONPATH=./source:./teacher-frozen:/path/to/RoboTwin python -u -m pointworld_dp3.multi_object \
  --controller-preset unified_v36 --n-objects 3 --full-random --use-subgoal \
  --policy policies/G-fullrand-clean-r2/best.pt,policies/G-fullrand-clean/best.pt,policies/G-merged-r1/best.pt,policies/G-v3-r0/best.pt,policies/G-v4-r0/best.pt,policies/G-v4-r1/best.pt \
  --edge-policy policies/G-multi-edge-r4a/best.pt,policies/G-multi-edge-r4b/best.pt,policies/G-fullrand-clean-r2/best.pt,policies/G-merged-r1/best.pt,policies/G-v4-r0/best.pt,policies/G-v4-r1/best.pt \
  --triangle-policy policies/G-triangle-fullrand-r3/best.pt,policies/G-multi-edge-r4a/best.pt,policies/G-merged-r1/best.pt,policies/G-v3-r0/best.pt,policies/G-triangle-fullrand-r3/best.pt,policies/G-v4-r1/best.pt \
  --bystander-policy policies/G-bystander-r6a/best.pt,policies/G-bystander-r6b/best.pt,policies/G-bystander-r5b/best.pt,policies/G-multi-edge-r4a/best.pt,policies/G-fullrand-clean-r2/best.pt,policies/G-merged-r1/best.pt \
  --seeds 88203012 --output ./demo_out
```

## 5. 模型权重

纯几何默认模式（不启用 `--shield-4a`）所需 **12 组 DP3+ 策略权重全部齐全**，且包内已附 4A 安全盾微调差量 `delta-4a/best.pt`（共 13 个权重文件，全部通过 `manifest.json` SHA-256 校验）：

- `G-fullrand-clean-r2`：[policies/G-fullrand-clean-r2/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-fullrand-clean-r2/best.pt)（82,498,134 B，SHA-256 `e7fe5dfa0c53...`）
- `G-fullrand-clean`：[policies/G-fullrand-clean/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-fullrand-clean/best.pt)（82,498,134 B，SHA-256 `79dc2e3ffd5d...`）
- `G-merged-r1`：[policies/G-merged-r1/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-merged-r1/best.pt)（82,496,406 B，SHA-256 `bcb6789688f2...`）
- `G-v3-r0`：[policies/G-v3-r0/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-v3-r0/best.pt)（138,212,254 B，SHA-256 `f941066dcbb7...`）
- `G-v4-r0`：[policies/G-v4-r0/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-v4-r0/best.pt)（82,496,790 B，SHA-256 `9beb66306117...`）
- `G-v4-r1`：[policies/G-v4-r1/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-v4-r1/best.pt)（82,496,854 B，SHA-256 `5fa2f40e117d...`）
- `G-multi-edge-r4a`：[policies/G-multi-edge-r4a/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-multi-edge-r4a/best.pt)（82,498,134 B，SHA-256 `b5128bb3a93a...`）
- `G-multi-edge-r4b`：[policies/G-multi-edge-r4b/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-multi-edge-r4b/best.pt)（82,498,134 B，SHA-256 `fbc05d062777...`）
- `G-triangle-fullrand-r3`：[policies/G-triangle-fullrand-r3/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-triangle-fullrand-r3/best.pt)（82,494,806 B，SHA-256 `8b97dd1e5f8a...`）
- `G-bystander-r6a`：[policies/G-bystander-r6a/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-bystander-r6a/best.pt)（82,514,710 B，SHA-256 `514764c0f935...`）
- `G-bystander-r6b`：[policies/G-bystander-r6b/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-bystander-r6b/best.pt)（82,514,710 B，SHA-256 `a2cea0061cef...`）
- `G-bystander-r5b`：[policies/G-bystander-r5b/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/G-bystander-r5b/best.pt)（82,514,582 B，SHA-256 `a8445ddc5a0b...`）
- `delta-4a`：[policies/delta-4a/best.pt](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/policies/delta-4a/best.pt)（43,708,042 B，SHA-256 `9fe7b0e1a2ea...`）

> 注：纯几何模式实测性能与 4A 安全盾旗鼓相当且推理更快，无需挂载 13.04 GB `base-4a` 大底座；仅当显式开启 `--shield-4a` 时才需另挂外部 `base-4a`。

## 6. 实验结果与可视化（主要指标、对照实验、必要配置与图表/Demo）

A800 全程 0 仿真报错：`unified_v36` 正常多物体 **163/176 (92.6%)**、随机开发 **91/96 (94.8%，旁物扰动降至 18)**、封存随机双物体 **55/60 (91.7%)**、全部多物体总计 **356/388 (91.8%，历史最高)**、单物体全随机零回归 **223/240 (92.9%，未见形状 65/72=90.3%)**；`unified_v35` 封存随机双物体 **56/60 (93.3%)**、盲测总计 **104/116 (89.7%)**、总计 **355/388 (91.5%)**；纯几何模式实测 `multi-normal-n2-core-geo` 95.8%、`multi-random-n3-core-geo` 95.8%、盲测 `multi-random-n3-indep-geo` 87.5%。完整发布包内 243/243 单元测试通过。

**评测报告与对照清单**（无额外大体积视频，可视化与日志总计 **0.00 MB** ≤ 50 MB）：

- [完整发布包评测报告（reports/）](%E5%AE%8C%E6%95%B4%E5%8F%91%E5%B8%83%E5%8C%85/reports)
- [封存双物体60局逐种子对照.csv](%E5%B0%81%E5%AD%98%E5%8F%8C%E7%89%A9%E4%BD%9360%E5%B1%80%E9%80%90%E7%A7%8D%E5%AD%90%E5%AF%B9%E7%85%A7.csv)
- [算法与对照/](%E7%AE%97%E6%B3%95%E4%B8%8E%E5%AF%B9%E7%85%A7)

## 7. 分析（成功/失败案例、结论与局限）

成功/失败与逐种子对照：见 [封存双物体60局逐种子对照.csv](封存双物体60局逐种子对照.csv) 与 [成功失败与迭代分析.md](成功失败与迭代分析.md)。双体共同失败 3 例，v36 恢复 `seed 687694968`（梯形+非对称），回归 2 例超时：`100948545`（三角形+梯形）与 `536738913`（十字+三角形）；`1946734679`（十字+六边形）两版均成功。三体独立纯几何 v36 由 20/24 升至 21/24，而 4A 组由 21/24 降至 20/24，实际部署优先使用无需大底座的纯几何模式。

更多逐例检索与原始证据：[成功失败与迭代分析](%E6%88%90%E5%8A%9F%E5%A4%B1%E8%B4%A5%E4%B8%8E%E8%BF%AD%E4%BB%A3%E5%88%86%E6%9E%90.md) ｜ [权重核对与缺口总表](../../%E6%9D%83%E9%87%8D%E6%A0%B8%E5%AF%B9%E4%B8%8E%E7%BC%BA%E5%8F%A3.csv)
