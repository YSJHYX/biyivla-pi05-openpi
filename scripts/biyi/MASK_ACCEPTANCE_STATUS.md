# 掩码训练路径准备状态

隔离树 pi05-mask-acceptance，分支 local/hand-mask-acceptance，基于 92ca5cd。未修改现用 checkout 和其他隔离工作树。只做本地提交，无推送或部署。

Harry 的指示仍是等真实 G7 DAgger 数据完成质检和导出后，再另行指示完整训练入口验收。当前不执行 CPU 完整入口（`train_pytorch.py --offline-mask-acceptance`），不连接 GPU 容器，不加载真实 π0.5 权重，不加载优化器。

## 已验收（2026-12-15，树外检查 `run_tests.sh mask`）

全部是 CPU、合成数据、仓库自带的 CPU 替身专家（跑的是真实的 `PI0Pytorch.forward`），没有 optimizer.step，没有权重读写。接管数据来自合成检查产物：生产控制回路 + 模拟设备录制，经 AVP curator 和 data-engineering 的手部检查导出（`simulation: true`、`training_ready: false`）。基础示教一半用合成小数据集，可选读本地的第一轮真机数据。

- 单元 15 项（`mask_acceptance_test.py` 的树外副本）：掩码外臂记录及 padding 的输入/loss/梯度隔离、有效手动作变化、clean 臂监督、默认均值归约、跨模式/来源和零标签拒绝。
- 混训 loader 11 项（`test_mask_mixed_loader.py`），走的是生产配置 `LeRobotBiyiVLADataConfig` 自己的 repack、BiyiVLAInputs 和 pi0.5 模型变换（含 tokenizer），再经 `TorchDataLoader` 合批、`stage1_loss(mask=…)`：
  - 每个样本带自己的 `action_mask` bool[H,32]。基础示教行在真实步上 17 维全真，padding 步为假；接管行只有录制的 `expert_action_mask` 标出的手部关节为真，策略臂恒为假，padding 步为假。
  - 无标签或跨模式世代的接管窗口不进数据集（与标签和计划的暴力枚举一致）。
  - 标签与动作逐行对齐：未归一化时窗口第 h 行的动作就是产物里第 h 个 `recorded_action`。
  - 混合 batch 的损失 = 两个来源各自损失按有效元素数的加权平均；接管行的臂 +1000 不改变损失和任何梯度，基础行的臂、接管行被标注的手关节发生变化都会改变。
  - shuffle 遍历全部窗口；spawn 出的 DataLoader worker 读出的 batch 与主进程一致。
  - 可选（`G7_BASE_DATASET`）：本地真实基础数据集 task3b 第 9 集（place the motor into the fixture，1327 窗口）与接管窗口同批，结果 27 项全过。
- 单来源验收脚本 `mask_training_acceptance.py` 的 `clean_fixture`/`load_clean`/`load_takeover`/`make_batch`/`run_once`/`verify` 在两个来源上通过；它的 `main`（即暂停的入口）没有启动。
- 正式仓自己的可行性探针 `scripts/biyi/hand_mask_probe_test.py` 在正式仓里只读运行，5 项通过。它不经过 loader 和合批。

## 读合成检查产物时改掉的三处（只关于检查产物，不是对真机数据的推断）

1. 原验收脚本的配置没有 tokenizer，prompt 以 `numpy.str_` 留在样本里，`TorchDataLoader` 合批失败（即上次暂停入口时看到的现象）。现在两个来源都走生产变换链。
2. 手部检查产物不是基础数据集的布局：没有 `action` 特征（由 `recorded_action` 供给），腕部相机特征名是 `observation.images.right_wrist`。`takeover_data_config(base, artifact)` 从基础配置派生读取配置，只改 repack；两个来源各自 repack，之后的变换共用一条。特征名不动。
3. data-engineering 包要求 Python 3.12，训练环境是 3.11，进程内 `import vla_data` 直接语法错误。产物回读改为用 `OfflineMaskAcceptance.data_engineering_python` 指定的解释器在子进程里做，那个包不再进入训练进程的 import path。

## 真机 DAgger 数据的位置（与合成检查产物无关）

- hand_only_v1 episode 在两个校验器里都必须是 `training_ready: false`：AVP curator 记 `MASK_AWARE_TRAINING_LOADER_NOT_CONNECTED`，data-engineering 记 "not eligible for the unmasked training loader"。这是说它不能进无掩码 loader，不是说数据不可用；掩码 loader 要求的正是这个标记。
- 标准路径对真机 hand_only_v1 的处理是按设计确定的：AVP mask-preserving curator 产出 Curated v1，标准 `export-lerobot` 拒收它（`HAND_ONLY_REQUIRES_OFFLINE_MASKED_ARTIFACT`，writer: "hand_only_v1 cannot be written as unmasked action"），它只能经离线掩码产物进训练。
- 现在缺的是两段尚未写的代码，不是任何需要"打开"的开关：(1) live 录制（`frames.jsonl` 等）到 RAW v4 的正式适配器，目前只有树外的合成 dry-run 版；(2) 面向真机 episode 的训练可用掩码导出及其读取（data 树 `docs/HAND_ONLY_OFFLINE.md` 预留的下一步），现在只有只收合成的检查产物版。
- 这两段写的时候，训练侧读取要反过来要求 `hardware_execution: true`、`simulation: false`，合成检查产物永远不能进训练。

## 尚未验收或未开启

- 生产训练循环没有接入混训：`train_pytorch.py` 仍是单来源数据集加无掩码的 `stage1_loss(model, observation, actions)`；`stage1_loss(mask=…)` 仍只允许显式 CPU 验收。
- 上面两段真机链路的代码：录制到 RAW v4 的正式适配器，真机 episode 的训练可用掩码导出。
- 归一化统计量沿用基础数据集的。不要对混合数据集不加掩码地重算统计量，那会把策略臂的记录算进去（探针的 `test_stock_unmasked_path_leaks_takeover_arm` 就是这件事）。
- 没有按来源配比的采样器，基础窗口与接管窗口等概率。
- 完整入口、真实权重、GPU、真实数据都要等 Harry 后续指示。
