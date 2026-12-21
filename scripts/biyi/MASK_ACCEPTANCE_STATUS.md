# 掩码训练路径准备状态

掩码训练路径写在分支 `local/hand-mask-acceptance`（基于 fork 的 main 92ca5cd），2026-12-15 并入 `local/g7-web-offline`（`~/pi05-g7-web`）。现用 checkout 和其他隔离工作树未动。只做本地提交，无推送或部署。

Harry 的指示仍是等真实 G7 DAgger 数据完成质检和导出后，再另行指示完整训练入口验收。当前不执行 CPU 完整入口（`train_pytorch.py --offline-mask-acceptance`），不连接 GPU 容器，不加载真实 π0.5 权重，不加载优化器。

## 已验收（2026-12-15，树外检查 `run_tests.sh mask`）

全部是 CPU、合成数据、仓库自带的 CPU 替身专家（跑的是真实的 `PI0Pytorch.forward`），没有 optimizer.step，没有权重读写。接管数据来自合成检查产物：生产控制回路 + 模拟设备录制，经 AVP curator 和 data-engineering 的手部检查导出（`simulation: true`、`training_ready: false`）。基础示教一半用合成小数据集，可选读本地的第一轮真机数据。

- 单元 15 项（`mask_acceptance_test.py` 的树外副本）：掩码外臂记录及 padding 的输入/loss/梯度隔离、有效手动作变化、clean 臂监督、默认均值归约、跨模式/来源和零标签拒绝。
- 混训 loader 11 项（`test_mask_mixed_loader.py`），走的是生产配置 `LeRobotBiyiVLADataConfig` 自己的 repack、BiyiVLAInputs 和 pi0.5 模型变换（含 tokenizer），再经 `TorchDataLoader` 合批、`stage1_loss(mask=…)`：
  - 每个样本带自己的 `action_mask` bool[H,32]。基础示教行在窗口的每一步 32 维全真（17 个物理维加模型补齐的 15 维），含 episode 末尾被截断补齐的步，与无掩码训练一致（用户 2026-12-16 决定）；接管行只有录制的 `expert_action_mask` 标出的手部关节为真，策略臂恒为假，补齐步为假。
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
- 真机 DAgger 数据不走上面的合成检查产物：数据工程控制台在批次声明为“真机 DAgger 数据”后，由 AVP curator 清洗、D3 质检、带掩码导出，发布到独立的 `PPPPPilot/BiyiDAgger`；训练侧由 `openpi/training/dagger.py` 读这个发布数据集（见下一节）。
- 训练侧的 preflight 要求该数据集的 provenance 把每个 episode 都标成真机手部接管（`label_contract: hand_only_v1`、`episode_source: online_takeover`、带 `dagger` 标签）。合成检查产物读不进这条路：它没有 `action` 特征，腕部相机用的是存储角色名，也没有这样的 provenance。

## 真机 DAgger 链路接入训练侧（2026-12-15，只做了本地 CPU 验证）

live 录制、RAW v4 归档与训练侧读取都在 `~/pi05-g7-web`（分支 `local/g7-web-offline`）；控制台闸门到发布在 `~/data-g7-offline`，掩码保留的 curator 在 `~/g7-offline`。由 `run_tests.sh` 的树外检查覆盖。

- 设置 `BIYI_DAGGER_LOCAL_ROOT` 指向 BiyiDAgger 的本地快照即开启混训；不设置时训练与之前完全一致。`BIYI_DAGGER_REPO_ID` 默认 `PPPPPilot/BiyiDAgger`，`BIYI_DAGGER_REPEAT` 是每个 DAgger 窗口每轮出现的次数（默认 1）。
- 读法：`DaggerDataset` 按生产配置派生读取配置，窗口化 `action` 与 `expert_action_mask`；每个 DAgger 帧都有标签，所以每个帧都是一个窗口；窗口在 episode 末尾被 LeRobot 截断的步不带标签。基础示教与 DAgger 行经各自的 repack 后共用同一条生产变换链（含 tokenizer），归一化沿用基础数据集的统计量。
- 损失：`stage1_loss(..., masked_training=True)` 是训练路径，不限设备；显式 CPU 验收分支原样保留。DAgger 行只监督被录制的纠正标出的手部关节，策略臂和未标注的手关节既不进 flow 目标也不进 `x_t`（它们的模型输入是与样本无关的噪声）；补齐步不监督；模型补齐的 15 维是零，与无掩码训练和推理时一致。基础示教行在窗口每一步 32 维全监督（17 个物理维加模型补齐的 15 维），`x_t` 与无掩码训练相同，所以只有基础示教的 batch 与无掩码训练的损失和参数梯度逐位相同。
- 启动工具：preflight 按基础数据集的方式检查 DAgger 快照（含逐帧标签、fps 一致、provenance）；正式 run manifest 记录 DAgger 快照的身份，换数据后 resume 会被拒；显存冒烟的证据同样绑定 DAgger 快照；`equivalent_epochs` 只计基础示教曝光。
- 树外检查 `run_tests.sh dagger`（`test_dagger_loader.py`，16 项）：读取与窗口、标签与动作逐行对齐、混合 batch、掩码损失及其隔离、`repeat`、shuffle 与 spawn worker、训练用 loader 与样例 loader、preflight 的接受与拒绝、启动工具的记录；另用数据工程链路对合成批次导出的替身数据集（`make_dagger_lerobot.py`，发布格式：两路视频 + 逐帧 `expert_action_mask`）读了一遍，并可选地把本地真实基础数据集 task3b 第 9 集的 1327 个窗口与 DAgger 窗口放进同一批。

## 第二轮修复（2026-12-16/17，仍然只有本地 CPU 验证）

训练目标与边界：

- 目标函数不再信任上游：DAgger 行标了机械臂、标了模型补齐维、基础行只在部分时间步被声明为完整监督、一个窗口没有任何标签、DAgger 行的模型补齐维不是零、掩码 dtype 或 horizon 不对，都在目标函数入口被拒绝（`torch_objective.py`）。生产 loader 交出的 batch 满足全部条件（`test_p5_objective_guards.py`）。
- 12 项跨关节、跨时间耦合替身的 CPU 验收（`test_p5_cpu_acceptance.py`）：随机数、噪声、时间、输入和参数固定；clean batch 的损失与参数梯度和无掩码逐位相同；改动 DAgger 的策略臂、未标注手部动作或补齐步，不影响有效输入、损失和梯度；污染模型补齐维被拒绝（否则会改变有效元素的损失）；有效专家手部动作改变损失和梯度。
- 归一化统计只算基础示教（`compute_norm_stats` 设了 DAgger 源也只读基础数据集，输出与不设时逐字节相同）；普通 reader 拒绝被当作基础数据集的接管数据集；DAgger 行的状态保留机械臂的实测观测。
- 指标（`training_metrics.py`）：保留第一轮的 `elements/*`、`weight/online_takeover`、`loss/*`、`equivalent_epochs`；新增 `windows/*`、`timesteps/*`、`timesteps/online_takeover_padding`、`ratio/online_takeover_padding`、`contribution/*`、`theoretical/exposure_online_takeover`，以及按日志区间一次统计的 `interval/*`。几个容易混的口径各用自己的名字：batch 元素占比的算术平均（`weight/online_takeover`）不等于整个区间的元素总占比（`interval/ratio_online_takeover_elements`）；各 batch 来源均值的平均（`loss/<source>`）不等于区间内该来源全部元素的均值（`interval/loss_<source>`）；数据集规模推出的理论曝光（`theoretical/...`）不等于实际抽到的窗口占比（`interval/exposure_online_takeover`）。
- 混合权重不变：默认 `BIYI_DAGGER_REPEAT=1`、默认 shuffle、默认采样器、默认归约（全局有效元素均值，每个元素权重 1），来源权重 1 : 1，没有 4× 权重，没有来源过采样，不强制每个 batch 含 DAgger。当前每个有效监督元素等权。在 32 个完整 clean 窗口与一个三步 PINCH 窗口的示例中，DAgger 有效监督元素约占 0.012%。固定输入的 CPU 替身模型实验测得其梯度投影占比约为 0.11%。该实验不能预测正式模型或真实训练中的梯度贡献。（示例：clean 元素 51,200、DAgger 元素 6，占比 0.01172%。）三种归约的离线对照在 `fixes_round2/after/p5_reduction_comparison.md`；窗口等权与分来源均值两种只用于分析，不是生产默认。

快照、配对与 launcher：

- 快照身份只有一个实现（`dataset_snapshot.py`），launcher、preflight、训练 loader、显存冒烟记录都读它：快照冻结之后任何文件被改（动作、标签、视频、来源清单），即使把 trainer 直接指到它上面也会被拒；trainer 读数据前先与 run manifest 绑定。
- launcher 的 `freeze-dagger`、preflight、训练 loader 共用同一个逐集检查（`dagger.check_records`）：每一帧都有手部标签、不含臂标签。第二轮之前 freeze 不查表，一张带臂标签的表能被冻结；现在连冻结都过不了。
- 配对逐项进行（帧率、状态/动作定义、相机角色、腕部变换、手部坐标域、关节顺序），每项读两个数据集各自记录的内容，preflight 打印 `PAIRING` 表。接管数据集一侧：没有记录的项记为 unverified、与来源契约不符记为 mismatch，都拒绝，不替它补。基础数据集一侧（正常数据）：按用户 2026-12-17 的决定**永久豁免**——没有记录、各行不一致或与接管数据集不同，都只记为 `exempt` 并打印 `PAIRING NOTE`，不拒绝，过去与将来的正常数据相同。所以现有第一轮基础数据集（没有记录手部坐标域和关节顺序）可以直接混训，无需补全；此前的补全方案保留在 `fixes_round2/candidates/base_pairing/README.md` 作为备查。

以上全部是替身数据与 CPU 单元/集成检查，没有启动训练入口、没有加载权重、没有用 GPU，也没有真机数据或真机设备参与；不能当作真机验收。

## 尚未验收或未开启

- 训练循环接入混训的代码已写（`train_pytorch.py` 用带掩码的 loader 与损失，样例 loader 保持两字段），但没有执行过：没有启动过训练入口，没有加载真实 π0.5 权重、优化器或 GPU。冒烟和正式训练都是单卡，要先在 H20 上带 `BIYI_DAGGER_*` 跑一次 `gpu-smoke`。
- 真机 DAgger 数据还没有一份：`PPPPPilot/BiyiDAgger` 目前是空的，等真机采集、质检和发布。本地检查用的都是合成数据。
- 归一化统计量沿用基础数据集的。不要对混合数据集不加掩码地重算统计量，那会把策略臂的记录算进去（探针的 `test_stock_unmasked_path_leaks_takeover_arm` 就是这件事）。
- 来源配比只有 `BIYI_DAGGER_REPEAT`（DAgger 窗口每轮重复的次数），没有按来源采样的采样器。
- 混训日志里的损失是全部有标签元素的均值（每个元素权重 1）。只有基础示教的 batch 与无掩码训练的 32 维均值逐位相同；混入 DAgger 后多了手部纠正元素的均值，与之前的运行比较时看 `loss/clean_demo`。
