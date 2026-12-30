# BiyiVLA π0.5（biyivla-pi05-openpi）

HeymanDex / BiyiVLA 的 π0.5 策略仓，基于 [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi)。机器人为 RM65-B 机械臂 + SG100 灵巧手。本仓包含：

| 组成 | 位置 | 作用 |
|---|---|---|
| 推理 Web 控制台与效果评估页 | `scripts/biyi_web/` | 本机网页上加载模型、连接相机与真机、执行策略、G7 手部接管录制、六步加权评分 |
| 模型服务 | `scripts/biyi/infer_pi05.py`、`infer_pi05_rtc.py` | 标准 / RTC 两种 π0.5 WebSocket 推理服务 |
| 真机客户端与 G7 接管 | `scripts/biyi_real/` | `run_pi05_real.py` 把策略动作接到 RM65 与 SG100；`g7_dagger.py` 等实现 G7 手套接管与 RAW 录制；`closure_evidence/` 存闭合量证据 |
| 训练 | `scripts/biyi/`、`scripts/train_pytorch.py`、`src/openpi/training/` | Stage-1 全量微调（stock PyTorch π0.5 FFT）、校验与早停、DAgger 混训、checkpoint 生命周期 |
| 策略适配 | `src/openpi/policies/biyivla_policy.py` | 17 维物理动作与 32 维模型动作之间的转换 |
| 备选推理运行时 | `scripts/biyi_v2/` | 原生 / RTC v2 的两个进程（服务端 + 真机客户端），无控制台与 G7 接管 |

本文件是本仓唯一的说明文档。上游 openpi 的说明保留在 git 历史里（`git show 15a9616:README.md`）。

## 目录

1. [运行环境与安装](#1-运行环境与安装) · 2. [工作目录](#2-工作目录) · 3. [推理 Web 控制台](#3-推理-web-控制台) · 4. [G7 手部接管（--dagger-live）](#4-g7-手部接管--dagger-live) · 5. [效果评估页](#5-效果评估页) · 6. [标准推理与 RTC 模型服务](#6-标准推理与-rtc-模型服务) · 7. [独立真机客户端](#7-独立真机客户端) · 8. [训练](#8-训练) · 9. [跨仓接口](#9-跨仓接口) · 10. [常见问题](#10-常见问题) · 11. [离线验证](#11-离线验证) · 12. [保留的上游文档](#12-保留的上游文档)

## 1. 运行环境与安装

系统基线是 Ubuntu 22.04、x86_64（上游测试过的组合）；Ubuntu 24.04、ARM / Jetson 需要另做轮子、驱动和 SDK 兼容性验证。本仓用到两个（可选第三个）Python 环境，各有自己的配置文件：

| 用途 | 环境配置文件 | Python | 说明 |
|---|---|---|---|
| 模型环境：推理服务、训练、树内测试 | `pyproject.toml` + `uv.lock`（本仓） | 3.11（`.python-version`） | torch 2.7.1、JAX 0.5.3、lerobot（锁在提交 `0cf8648`）等 |
| 真机环境：网页控制台、RealSense 相机、真机客户端 | AVP-SG100 仓的 `requirements.txt` + 本仓 `scripts/biyi_real/requirements.txt` | 机器人电脑为 conda 环境 `avp_sg100`；本机数采环境 3.14 | 控制台后端需要 numpy、pillow、pyyaml、pyrealsense2、msgpack、`websockets>=11` |
| g05 模型（可选） | `TestVLA` 仓自己的安装说明 | — | 只在控制台里选用 g05 时需要 |

资源：推理需要 NVIDIA GPU（上游估计显存大于 8 GB，实际按 checkpoint、图像与采样步数测）；Stage-1 是全参数微调（不是 LoRA），上游估计显存大于 70 GB，必须先做显存冒烟；多卡训练是 DDP，每张卡各存一份模型与优化器状态，显存不会合并；每份含优化器状态的 checkpoint 约 22 GB，以第一次保存为准。环境、缓存、模型、数据集与 checkpoint 放在容量足够的 SSD 上。

模型权重、私有数据集、AVP-SG100 与 SG100 厂商 SDK 不是 `uv sync` 之后自动就有的资源，需要另行准备（见 1.5、1.6、8.3）。

### 1.1 系统依赖

只装系统依赖，不装 Python 包：

```bash
sudo apt update
sudo apt install -y \
  git git-lfs curl ca-certificates \
  build-essential cmake pkg-config \
  ffmpeg libgl1 libglib2.0-0 libegl1 libglfw3 \
  libusb-1.0-0-dev libudev-dev \
  unzip rsync tmux
git lfs install
nvidia-smi -L        # GPU 能正常列出
```

不需要完整 CUDA Toolkit 或 `nvcc`。FFmpeg 用于数据集视频读取（TorchCodec）；`nvidia-smi` 显示的 CUDA 版本不是 Python 环境实际使用的 runtime，后者看 `torch.version.cuda`（本仓为 12.6 系列）。

### 1.2 模型环境

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # 安装 uv；先看清脚本内容再执行
export PATH="$HOME/.local/bin:$PATH"
git clone https://github.com/YSJHYX/biyivla-pi05-openpi.git
cd biyivla-pi05-openpi
export UV_CACHE_DIR=/data/uv-cache UV_LINK_MODE=copy     # 缓存放数据盘；copy 让下面的补丁改到本环境的独立副本
uv python install 3.11
uv venv --python 3.11 .venv                              # 新建环境；已有 .venv 时不要重建正在使用的环境
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --group dev       # 按 uv.lock 安装项目与开发依赖
.venv/bin/python -c 'import openpi, openpi_client; print(openpi.__file__); print(openpi_client.__file__)'
```

| 项目 | 锁定版本（`uv.lock`） |
|---|---|
| Python | 3.11 |
| PyTorch / TorchVision | 2.7.1 / 0.22.1（CUDA 12.6 runtime） |
| JAX / jaxlib | 0.5.3 |
| Transformers | 4.53.2，另需 1.3 节的补丁 |
| NumPy | 1.26.4 |
| huggingface-hub | 0.32.3（命令是 `huggingface-cli`，没有 `hf`） |
| LeRobot | Git 提交 `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` |

不要在这个环境里另装最新版 `lerobot`、`torch`、`transformers`，也不要默认安装 `--all-groups`（`rlds` 组不需要）。`GIT_LFS_SKIP_SMUDGE=1` 是仓库对 LeRobot Git 依赖的安装要求，不会下载训练数据。本手册不要求 Conda；已激活其他 Conda / venv 时先退出，再用明确的解释器路径。

缓存放数据盘时，在执行上面的命令前设置：`HF_HOME`、`TORCH_HOME`、`OPENPI_DATA_HOME`（tokenizer 等上游资源）、`UV_CACHE_DIR`、`UV_PYTHON_INSTALL_DIR`、`UV_PROJECT_ENVIRONMENT`、`TMPDIR`，并建好这些目录。

### 1.3 Transformers 必需补丁

只装 Transformers 4.53.2 不够：仓库补丁涉及 Gemma / PaliGemma / SigLIP 的 AdaRMS、精度与 KV-cache 行为。下面的命令只作用于上一步建立的模型环境：

```bash
BIYI_TRANSFORMERS_DIR="$(.venv/bin/python -c 'from pathlib import Path; import transformers; print(Path(transformers.__file__).parent)')"
.venv/bin/python -c 'import transformers; assert transformers.__version__ == "4.53.2"'
cp -R src/openpi/models_pytorch/transformers_replace/. "$BIYI_TRANSFORMERS_DIR/"
for f in models/gemma/configuration_gemma.py models/gemma/modeling_gemma.py \
         models/paligemma/modeling_paligemma.py models/siglip/modeling_siglip.py models/siglip/check.py; do
  cmp "src/openpi/models_pytorch/transformers_replace/$f" "$BIYI_TRANSFORMERS_DIR/$f" || break
done
```

逐文件 `cmp` 核对补丁，而不只看版本号：`check.py` 的检查函数实际只返回版本是否等于 4.53.2，不能单独证明模型文件已替换。若环境曾以 hardlink 方式安装过包，仅设置 `UV_LINK_MODE=copy` 不会断开原有硬链接，先在已停止模型任务的环境里 `GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --group dev --link-mode copy --reinstall-package transformers`，再复制补丁。重装或升级 Transformers 之后都要重新复制并核对补丁。

### 1.4 模型环境验收

以下检查不连接机器人，也不下载完整模型。

```bash
.venv/bin/python - <<'PY'
import importlib.metadata as metadata
import sys
import torch

assert sys.version_info[:2] == (3, 11)
assert torch.__version__.split("+")[0] == "2.7.1"
assert metadata.version("transformers") == "4.53.2"
assert metadata.version("numpy") == "1.26.4"
assert metadata.version("jax") == "0.5.3"
print("Torch CUDA runtime:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA 不可用，先检查驱动与解释器"
assert torch.cuda.is_bf16_supported(), "本流程要求 BF16"
x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize()
assert torch.isfinite(x @ x).all()
print("MODEL_ENV_GPU = PASS")
PY
ffmpeg -version
.venv/bin/python -c 'import av, cv2; print("PyAV:", av.__version__, "OpenCV:", cv2.__version__)'
.venv/bin/python -c 'from torchcodec.decoders import VideoDecoder; print("TORCHCODEC_IMPORT = PASS")'
# 预缓存 PaliGemma tokenizer：下载公开的 gs://big_vision/paligemma_tokenizer.model 到 $OPENPI_DATA_HOME；
# 即使 checkpoint 已在本地，首次推理仍需要这个文件，离线机器要事先缓存
.venv/bin/python -c 'from openpi.models.tokenizer import PaligemmaTokenizer; PaligemmaTokenizer(200); print("PALIGEMMA_TOKENIZER = PASS")'
```

PyTorch 流程可以把辅助的 JAX 运算放到 CPU，避免它与 Torch 争抢显存：`export JAX_PLATFORMS=cpu`（不影响 Torch 使用 CUDA）。单次矩阵运算不代表完整模型、优化器分配与保存 / 恢复一定成功，训练前还要做显存冒烟；TorchCodec 能导入也不代表某个数据集的视频必然可解码，训练前还要过数据预检。

### 1.5 真机环境

真机客户端依赖独立的 AVP-SG100 仓库与厂商 SDK，本仓的 `uv.lock` 没有锁定这套硬件依赖：模型环境装好不等于硬件可用。需要具备：

- 一份适配当前硬件的 AVP-SG100 及其数采环境（按该仓 README 的“运行环境与安装”建立；机器人电脑上现成的是 conda 环境 `avp_sg100`，`scripts/biyi_web/run.sh` 没给 `BIYIVLA_WEB_PYTHON` 时就用它）。
- RealSense D455（头部）与 D405（腕部），USB 3 连接，`pyrealsense2` 与 udev 规则按厂商步骤安装。
- RealMan API2 的 `Robotic_Arm` Python 包与原生库；`SG100_SDK_Publish` 的头文件、Linux x86_64 动态库和 `joint_angle_map_v3.0.json`（用 `SG100_SDK_DIR` 或 `--hand-sdk-dir` 指明）。
- 串口权限用用户组授予（`sudo usermod -aG dialout "$USER"`，重新登录后生效），不要把设备改成全员可写，也不要长期用 `sudo` 运行客户端；`ls -l /dev/serial/by-id/` 可以找出稳定的串口路径。

在真机环境里补上本仓客户端的依赖，并只做导入与文件检查（不实例化机器人或串口连接）：

```bash
<真机环境的 python> -m pip install -r scripts/biyi_real/requirements.txt
<真机环境的 python> -c 'import numpy, PIL, msgpack, websockets.sync.client, pyrealsense2; from Robotic_Arm.rm_robot_interface import RoboticArm; print("ROBOT_ENV_IMPORTS = PASS")'
```

不需要把完整的 OpenPI / Torch / JAX 装进真机环境。客户端运行时自己把 `packages/openpi-client/src` 与 `--avp-root` 加进模块路径，通常不用手工拼 `PYTHONPATH`。页面交互的离线检查另需 Node.js（见第 11 节）。

### 1.6 模型权重

| 类型 | 用途 | 必需内容 |
|---|---|---|
| 已转换的 π0.5 PyTorch 基座 | 初始化 Stage-1 | `model.safetensors`，大小与 SHA256 须与预检一致（见 8.3） |
| BiyiVLA 微调后的 step 目录 | 标准 / RTC 推理 | `model.safetensors` 和 `assets/biyi_stage1/norm_stats.json` |
| 可恢复训练的 step 目录 | 续训同一次正式训练 | 除模型与 norm assets 外还要 `optimizer.pt`、`metadata.pt`，实验目录要有 `wandb_id.txt` |

推理目录的最小结构：

```text
<step 目录>/
├── model.safetensors
└── assets/
    └── biyi_stage1/
        └── norm_stats.json
```

推理时传入实际的 step 目录，不是它上面的 run 目录，也不是 `model.safetensors` 文件路径；不要按目录名猜格式。同步整个 step 目录（`rsync` / `scp`），不要只拷权重而漏掉 `assets/`。本仓不提供私有训练结果的通用下载地址，从团队授权的模型仓库或已验证副本获取；不要把任意上游 `pi05_base` 当作已适配 BiyiVLA 的执行策略。基座默认放 `checkpoints/pi05_base_pytorch`（`BIYI_BASE_CHECKPOINT_DIR`），微调后的 checkpoint 放 `checkpoints/` 下，控制台的 `--checkpoint-root` 指向它们的根目录。

## 2. 工作目录

所有命令都在仓库根目录执行（`run.sh` 自己会切到仓库根）。

| 路径 | 内容 | 由什么指定 |
|---|---|---|
| `checkpoints/` | 基座与微调 checkpoint | 控制台 `--checkpoint-root`（默认仓库下的 `checkpoints/`） |
| `data/g7_dagger/<时间戳>/` | G7 接管录制：`runner.sock`（私有控制套接字，目录权限 0700）与 `episodes/` | 控制台 `--dagger-raw-dir`；独立客户端 `--dagger-socket`、`--dagger-raw` |
| `data/evaluations/` | 效果评估 JSON | 控制台 `--evaluation-dir` |
| `data/emergency_stops/` | 紧急停止时的关节角快照 | 控制台与客户端的 `--emergency-snapshot-dir` |
| `assets/`、`$BIYI_CHECKPOINT_BASE_DIR/pi05_biyi_stage1/<实验名>/` | 归一化统计量与训练运行目录 | 训练环境变量（见第 8 节） |

`data/` 不进 git。

## 3. 推理 Web 控制台

### 3.1 启动

```bash
cd /path/to/biyivla-pi05-openpi
export BIYIVLA_WEB_PYTHON=<真机环境的 python>      # 网页、相机与真机客户端用的解释器
bash scripts/biyi_web/run.sh \
  --host 127.0.0.1 --port 7860 --policy-port 8000 \
  --avp-root <AVP-SG100 仓库根> \
  --policy-python "$PWD/.venv/bin/python" \
  --robot-python "$BIYIVLA_WEB_PYTHON" \
  --checkpoint-root "$PWD/checkpoints"
```

浏览器打开 `http://127.0.0.1:7860`。启动网页不会自动加载模型、打开相机或连接机器人，也不会覆盖训练或 checkpoint 文件；硬件都在页面上点按钮才连接。

控制台自己启动模型服务（`127.0.0.1:8000`）与真机客户端，所以**不要再手动另开推理服务**：8000 端口已被占用时“加载模型”会报错，控制台也不会终止外部的进程。页面默认只监听本机；异机浏览器用 SSH 转发：

```bash
ssh -L 7860:127.0.0.1:7860 <用户>@<机器人电脑IP>
```

### 3.2 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host`、`--port` | `127.0.0.1`、`7860` | 网页监听地址与端口 |
| `--policy-port` | `8000` | 模型服务端口；不能与网页端口相同 |
| `--checkpoint-root` | 仓库下 `checkpoints/` | pi05 checkpoint 根目录 |
| `--policy-python` | `Settings.policy_python` | 模型环境的解释器（必须存在） |
| `--robot-python` | 启动控制台的解释器 | 真机客户端的解释器（必须存在） |
| `--avp-root` | `Settings.avp_root` | AVP-SG100 仓库根（能导入 `sg100_teleop`） |
| `--emergency-snapshot-dir` | `data/emergency_stops` | 紧急停止关节角 JSON 的保存目录 |
| `--evaluation-dir` | `data/evaluations` | 评估 JSON 的保存目录 |
| `--dagger-raw-dir` | `data/g7_dagger` | G7 接管录制目录（进行中与待审查的录制的工作目录，见 4.5） |
| `--dagger-data-dir` | `/mnt/archive/projects/biyivla_dagger`（模拟控制台为 `data/g7_dagger_sim_data`） | DAgger 数据**保留**到的文件夹；页面上“修改”应用的目录记在 `data/dagger_data_dir.json`（模拟为 `dagger_data_dir.sim.json`），下次启动沿用，本参数优先。也可以在 G7 面板里随时改（见 4.5） |
| `--g05-root`、`--g05-checkpoint-root`、`--g05-python` | 仓库旁的 `TestVLA`、自动识别、`$G05_PYTHON` | g05 模型的位置与环境 |
| G7 接管 | 见第 4 节 | `--dagger-live`、`--glove-port`、`--glove-sdk-dir`、`--closure-source`、`--aperture-neutral-mm`、`--aperture-active-mm`、`--closure-evidence`、`--dagger-mode`、`--policy-grasp-mode`、`--dagger-sim-socket` |
| `--station-lock` | 关 | 真机客户端取工位运动锁（工位负责人的显式选择：此后检查是否有其他发送方、是否重启、手是否已停）。`--no-station-lock` 仍被接受、是空操作（运动锁默认已关） |

### 3.3 操作顺序

1. **模型配置**：先选 pi05 或 g05，再选该模型目录下的 checkpoint。pi05 检查 `model.safetensors` 与 `assets/biyi_stage1/norm_stats.json`；g05 识别 `.pt/.pth` 并检查该 run 的 `.hydra/config.yaml` 与 `dataset_stats.json`。
2. 选择“标准推理”或“RTC 推理”，设置设备与采样步数，点“加载并启动模型”，等待就绪。切换模型、checkpoint 或模式前要先退出真机客户端并停止模型服务。
3. 检测相机，选 D455 / D405 序列号，点“连接相机”。两个窗口显示真实 RGB、实际采集 FPS 与帧龄；过期的图像不会继续标成 LIVE。
4. 填任务指令、RM65 IP 与端口、SG100 串口，点“连接并进入初始位姿”——**这一步会按原脚本把机器人移动到初始位姿**（见 7.1），随后完成 anchor 并请求首块动作。任务指令必须实际输入，输入框里的灰色示例不算。按钮置灰时上方会写明未满足的条件。
5. 出现“设备已准备完成”后点“开始执行”。这相当于原终端里的 Enter，触发原有的 A 使能顺序；执行频率 30 Hz，动作块长度取当前 checkpoint 的真实配置（pi05 为 50）。
6. “停止执行”：向真机客户端进程组发 SIGINT，等同在其终端按 Ctrl-C，沿用设备的释放流程；普通停止不生成关节角快照，相机预览与模型服务保留。
7. 红色“紧急停止”：先执行手部禁用、机械臂禁用与平滑停止，再把 D 边界的关节角快照写入 JSON，最后让客户端按 Ctrl-C 退出。页面可下载该 JSON。它沿用平滑停止语义，**不替代硬件急停**。

浏览器关闭或刷新不会停止正在运行的真机客户端；需要点“停止执行”或“紧急停止”。真机若 30 秒内未退出，控制台保留相机与模型并显示退出日志，不强行杀掉还在清理 SDK 的客户端。

### 3.4 相机与单次推理

- 控制台是两台相机唯一的采集者（RGB 640×480 @ 30 FPS，深度关闭，曝光与增益不变）。浏览器看的是 MJPEG；单次推理从同一采集缓存取原始 RGB。运行时应关闭占用同一相机的独立预览器或 recorder。
- 不连真机也可测试推理：模型与相机就绪后展开“执行参数与单次推理”，输入要测试的 17 维状态（6 个 RM65 关节弧度 + 11 个 SG100 关节弧度），点“运行单次推理”。页面显示 `[动作步数, 17]` 的动作、延迟与前六关节曲线，可下载 JSON。单次测试不发送动作；真机客户端运行期间禁止单次测试。
- 紧急停止的 JSON 字段：`unit`（rad）、`angle_type`（`absolute_joint_position`）、`arm_joint_angles_rad`、`hand_joint_angles_rad`、`state17_rad`、两组关节名、`d_pressed_at` 与 `d_pressed_monotonic_ns`、`feedback` / `sources`、`hand_last_command_rad`、`snapshot_complete` / `errors`。无法使用的关节写 `null`，不用指令值冒充反馈；SG100 的 MODE7 回调仍标为未验证的物理映射。

### 3.5 页面路由

页面：`/`（控制台）、`/evaluation`（评估页）。静态：`/app.js`、`/style.css`、`/evaluation.html`、`/evaluation.js`、`/evaluation.css`、`/company-logo.png`、`/company-icon.svg`（也是 `/favicon.ico`）。

接口：`GET /api/state`、`/api/models`、`/api/checkpoints`、`/api/devices`、`/api/logs`、`/api/evaluations/config`、`/api/evaluations/<文件>`、`/api/robot/emergency-snapshot`、`/api/cameras/raw/<相机>`、`/api/dagger/review/<head|right_wrist>/<帧号>.jpg`（仅待审查录制自己的媒体目录）、`/stream/head.mjpg`、`/stream/wrist.mjpg`；`POST /api/model/start`、`/api/model/stop`、`/api/cameras/start`、`/api/cameras/stop`、`/api/robot/prepare`、`/api/robot/enable`、`/api/robot/handoff`、`/api/robot/stop`、`/api/robot/emergency-stop`、`/api/inference`、`/api/dagger/start`、`/api/dagger/done`、`/api/dagger/key`、`/api/dagger/finish`、`/api/dagger/keep`、`/api/dagger/discard`、`/api/evaluations`。POST 需要本机 Host、同源 Origin 与页面的控制令牌。

### 3.6 pi05 与 g05 的推理区别

| 项目 | pi05 | g05 |
|---|---|---|
| 模型动作空间 | 32 维 | 27 维，保留 TestVLA 的 6+6+5 适配器 |
| 真机动作 | 17 维绝对弧度 | 17 维绝对弧度，按 arm / hand_thumb_index / hand_middle_ring 拼接 |
| 动作块 | 50 步 | 从 checkpoint 的 `data.action_size` 读取（当前任务为 32 步） |
| 图像输入 | 客户端补边缩放为 224×224 | 原始 640×480 RGB，使用 g05 自己的图像处理与 MEM 缓存 |
| RTC | 前缀引导与异步对齐 | 按 TestVLA 部署接口的“逐次重算”语义，执行窗口固定为 1，不传 pi05 前缀 |
| SG100 state | 现有 checkpoint command proxy | 新鲜有效的 MODE7 SDK-user 回调弧度；反馈缺失或超时则报错 |

选择 g05 时页面隐藏 pi05 的 guidance weight 与 attention schedule 参数，执行窗口、动作数量、曲线与 JSON 下载自动跟随模型。g05 需要使用 **RM65SG100Processor** 及本任务的 `arm` / `hand_thumb_index` / `hand_middle_ring` 统计量；官方 `g05-base` 可以在列表中查看，但它的其他机器人统计量不能直接用于当前的 RM65 + SG100，页面会说明不兼容原因并禁止启动。g05 运行环境未建立时页面会明确显示，不会回退到 pi05 的解释器去加载 g05；g05 环境的安装方法见 TestVLA 仓的 `训练说明.md`。g05 的位置与环境用 `--g05-root`（默认仓库旁的 `TestVLA`）、`--g05-checkpoint-root`（未指定时自动识别单数 / 复数目录，指定后严格使用该路径）、`--g05-python`（须已安装 TestVLA 的 g05 运行依赖）给出。

## 4. G7 手部接管（--dagger-live）

G7（Forsense）数据手套在策略执行中接管 **SG100 手**，RM65 臂始终由策略控制。接管期间的有效人工纠正被录成一条 RAW v4 `hand_only_v1` episode，供数据工程仓导出为真机 DAgger 数据集。

### 4.1 启动

在第 3.1 节的命令后追加：

```bash
  --dagger-live \
  --glove-port <G7 串口> \
  --glove-sdk-dir <G7 SDK 目录> \
  --closure-source aperture --aperture-neutral-mm 108.57 --aperture-active-mm 8.51 \
  --closure-evidence scripts/biyi_real/closure_evidence/right_g7v2_pinch_2026-12-15/closure-evidence.json \
  --dagger-mode 5
```

- `--dagger-live`（实物执行）必须带 `--glove-port`，且它与 SG100 的串口不是同一个；需要给出闭合量的标定证据，并由操作者配置接管的起始抓握模式。
- `--glove-sdk-dir`：默认取 `$G7_SDK_DIR` 或 `~/G7_sdk_1.2.8.7_linux_x86_64`。
- `--closure-source`：手部闭合量的来源，默认 `index_flexion`（校准后的食指 MCP 弯曲角）；`aperture`（拇指尖–食指尖距离）须显式选择，并同时给出 `--aperture-neutral-mm`（张开）与 `--aperture-active-mm`（捏紧），要求 `0 <= active < neutral`。这两个距离只在 `aperture` 下使用。
- `--closure-evidence`：`g7-closure-evidence-v1` 记录，证明这只手套的闭合量是按本次的来源与标定校准过的；没有它接管不会开始。仓里带着用户右手 G7V2 的记录（`scripts/biyi_real/closure_evidence/`，`aperture`，108.57 / 8.51 mm），拉下来即可用；运行时会重读记录引用的回放报告逐项核对，标定端点不同则拒绝。该记录只对这两个端点有效：换成别的端点或别的闭合来源都会被拒绝。给另一只手套生成记录见下文。
- `--dagger-mode`：没有可信模式读数时接管起始的抓握模式（1 自由、2 全握、3 三指、5 捏取、6 双指，是 AVP 的抓握形态，不是 SG100 的 MODE7）。它是控制台级配置，优先于页面为本次任务选的模式。

给另一只手套生成记录（不需要硬件）。两个工具都在 `scripts/biyi_real/`，在仓库根目录、真机环境（能导入 `sg100_teleop`、numpy、scipy 的那个解释器，即 AVP-SG100 的环境）里执行；AVP-SG100 仓库不在运行器默认位置（`/home/khan/AVP-SG100`）时用环境变量 `G7_AVP_ROOT` 指明：

```bash
export G7_AVP_ROOT=<AVP-SG100 仓库根>
python -I -B scripts/biyi_real/g7_mode5_replay_check.py <录制目录> --out <新目录>
python -I -B scripts/biyi_real/make_closure_evidence.py --out <新目录>/closure-evidence.json \
  --closure-source aperture --neutral-mm <张开距离> --active-mm <捏紧距离> \
  --take pinch-1=<新目录>/mode5_report.json
```

`<录制目录>` 是含 `replay.csv` 的会话目录（厂商工具 `examples/capture_replay/g7_replay` 录下的捏合；每次捏合一个 take，`--take` 可重复）。第一个命令把录制逐帧推过未改动的生产链并写出 `<新目录>/mode5_report.json`（`--selftest` 跑合成自检，不读录制）；第二个命令用运行器自己的检查重读报告，全部通过才写记录——合成自检报告、没有走完行程的录制都不写。报告放在记录所在的目录里时，记录用相对路径引用它：把记录和报告一起提交，录制本身不提交。默认来源 `index_flexion` 的记录还会写下所用校准文件的路径与哈希，运行时核对的是哈希。

### 4.2 操作流程

1. 照第 3.3 节加载模型、连接相机、连接机器人并“开始执行”，等真机客户端使能并稳定。
2. 在 G7 面板按 **A** 或点“G7 手部接管”。只接管 SG100，RM65 继续执行策略，点击后在一两个控制周期内生效。首拍遇到瞬时的原因（相机帧过旧或两路相差过大、手套这一拍没有新帧或给出无效帧、反馈过旧）时最多重试 0.5 秒，期间仍是策略控制；超时才拒绝，并在页面上用中文提示原因。**第一条真正生效的人工纠正自动开始录制**，接管之前的轨迹不写入。
3. 纠正完成后点“任务完成”（Done），等策略把臂带回初始位。点一次“启用手型数字键”后，数字键在本次接管期间一直有效，不依赖焦点（接管结束后自动停用）；臂回到初始位置之前、以及切换进行中，数字键会被拒绝并显示中文原因。按 **2** 切回 HAND（Mode 2）时，上一模式里不跟手的关节（例如从 PINCH 切过来时的拇指）会经限速斜坡走到手套此刻的位姿，所以按 2 的时候保持手静止约 1 秒；切到 PINCH / CLAW / 双指的行为不变。满足下方的自动结束条件后本条自动结束，不需要再点结束。
4. 没有有效纠正（0 帧）时也可以点“手动结束 DAgger 录制”：接管直接结束、不产生录制、不进审查，工作目录当时清掉。已有有效纠正时点它是正常收尾，不必等自动条件。手动与自动只收尾一次。
5. **审查并保留 / 丢弃**：接管结束后录制不自动归档，面板下方展开审查区块（没接过管就没有这个区块）。整理完成后并排回放头部与腕部两路原始画面（播放 / 暂停、帧滑块、单步），核对无误点**保留**才写入 RAW（写到哪由“DAgger 数据保存位置”决定，见 4.5；区块里会写明目标文件名）；点**丢弃**则把这条录制从录制目录**删除**，只留一条几百字节的记录（需第二次点击确认）。一条录制只决定一次。

结束时手保持在最后姿态，策略继续控制臂。**一次真机运行只能接管一次。** 接管进行中和有待审查的录制时，页面状态每 250 ms 刷新一次，其余时候 1 秒；各阶段状态用一句中文说明（如“正在归档”“等待审查”“录制已结束，正在准备审查…”）。

**停止与急停**：需要立即停止时直接用“停止执行”或“紧急停止”，不用等录制写盘。真机客户端原生的 D 是紧急撤权，不是网页的手动结束键。提前停止不会把未完成的录制改成成功。点“停止执行”时如果接管还在进行、已有未结束的录制，页面会先问一次：“确定 = 停止并删除这条录制；取消 = 回到页面先结束录制”；确认后这次运行的 episodes/ 在客户端退出时删除。已结束、待审查的录制则问：“确定 = 停止并删除这条录制；取消 = 回到页面先审查”。急停、故障、终端 Ctrl-C、关闭控制台这类无法问答的退出：录制留在录制目录里、不归档，日志和页面写明位置（见 4.5 的事后归档）。

### 4.3 自动结束的条件

每拍分别记录下列各项，全部满足才自动结束；缺任何一项就继续录、继续等（例如臂还没回到初始位）：

| 条件 | 说明 |
|---|---|
| 纠正已宣告完成 | 点过“任务完成” |
| 臂在初始位 | 来自臂的反馈，反馈龄不超过 100 ms |
| Mode 2 已请求并已生效 | 会话自己的模式切换已收敛 |
| 本次请求已被 backend 确认 | 回执晚于 Mode 2 请求，且最后被接受的命令等于最后一条请求 |
| 结束依据 | 有可用的实测手部姿态时由它确认（`measured_posture`）；本部署没有姿态测量时取“会话确认 + backend 对本次请求的回执”（`session_confirmation_and_backend_acknowledgement`），如实记为未经实测确认 |
| 没有运行故障 | 测量存在但读数缺失、过期（> 100 ms）、断连或非法时是反馈故障，拒绝结束 |

**手动结束与正式导出资格分开判断**：未满足自动条件时手动结束会记为 `manual_recording_end`，保留真实反馈，不补写 Mode 2 确认；它不属于来源契约 v5 的实测或回执样本，不能用导出页的现场确认替代。测量故障或写盘失败时手动结束被拒绝；没有有效纠正（0 帧）时手动结束也允许——接管直接结束，不产生录制、不进审查，工作目录当时清掉。

### 4.4 真实规则

- **RM65 反馈保护**使用机械臂反馈自身的接收时间。使能前、DAgger 每拍设备检查和底层反馈看门狗共用 **200 ms** 上限。超过上限的观测会触发保护，即使此时已有更新的反馈。运动目标看门狗仍为 150 ms，G7 接管会话和自动结束判断仍要求反馈龄不超过 100 ms。
- **臂不归策略以外的人**：接管只作用于手；接管首拍等于策略留下的手部姿态，形态关节保留策略的值，闭合量驱动的关节各自从当前位置延续（两端锚定：闭合量 0 回到完全张开、1 到完全合拢，中间线性穿过接管时刻的位置）。模式过渡与人工纠正都经过默认参数的 `JointCommandFilter`（4 rad/s 斜坡），记录的是生效命令。
- **任务 Mode 5 单开关**：接管的起始模式在任务准备时确定一次——可信的模式读数 → 控制台 `--dagger-mode` → 控制台 `--policy-grasp-mode`（由推理服务随元数据转给客户端，不是可信读数）→ 都没有则在终端上问一次，没有终端就拒绝启动。π0.5 只输出 17 维动作，不报告自己的抓握模式；4 为脚本控制源，面板拒绝。
- **grasp hold 默认关闭**：控制台里 `hand_hold` 复选框默认不勾，不勾即给客户端 `--no-hand-hold`。独立客户端对 pi05 默认开启（`--hand-hold` / `--no-hand-hold`）；带 `--g7-dagger` 时强制关闭，否则会覆盖接管的手部目标。
- **接管的重定向器与 AVP-SG100 的 G7 手部遥操是同一个定义**：`build_glove` 用 `create_hand_retargeter(hand_source="g7")`（thumb_j2 两端对调、index_j1 / little_j1 固定为 0），所以 FREE / HAND 下 thumb_j2 的跟手方向与 AVP 的 G7 遥操一致。
- **腕部相机只在推理接收端转一次 180°**：`run_pi05_real.py` 的 `WRIST_INPUT_ROTATION_DEG = 180`（`--wrist-input-rotation-deg 0` 恢复原样），因为 HF 数据集里的腕部图像在导出时转了 180°。只转给策略看的那一帧，RAW 归档不受影响。
- **v5 正式数据资格**：以实测姿态结束的接管照常导出；以“会话确认 + 回执”结束的接管在本地完整保存，导出时默认排除（`FINISH_NOT_CONFIRMED_BY_MEASUREMENT`），由现场人员在数据工程操作台逐条确认后导出；`manual_recording_end` 不能导出。模拟与替身数据带合成标记，导出、发布与训练侧都拒绝。
- **工位运动锁**：默认**不取**（2026-12-24 起）。真机客户端需要时以 `--station-lock` 显式取锁（`/var/lib/biyi-motion/station-v1`，由 AVP-SG100 的 `sg100_teleop.control.station_authority` 实现）；没有预置的工位在取锁时拒绝启动运动。`--no-station-lock` 仍被接受、是空操作。默认不取锁的代价：没有任何机制阻止两个程序同时驱动同一台机器人；不再检查重启，不再要求“手已停”的恢复流程；租约的 handoff 在放弃锁的进程里不可用。

### 4.5 录制结果

录制结束后，客户端在控制循环外等录制文件和相机画面写完，再启动独立 Python 进程解析记录、构建数组并校验。点**保留**后，客户端另起进程重新校验并写入 RAW。控制循环不等待这些进程。审查进程限时 80 秒，归档进程限时 120 秒。校验失败、超时或子进程异常时，工作副本会保留，审查区显示原因。

**工作目录**：控制台每次启动真机客户端时新建一个私有目录 `data/g7_dagger/<时间戳>/`（权限 0700），内含 `runner.sock` 与 `episodes/`。进行中、待审查、未决定的录制都在 `episodes/<录制>/`，始终在本机（`data/` 已被 git 忽略），扩容分区没挂载或路径填错都不影响录制本身。

**保留 = 写入数据文件夹**：接管结束、整理（媒体排空 + 校验）完成后，页面上点**保留**才写成 RAW v4 `hand_only_v1`：`<数据文件夹>/raw/episode_XXXXXX.npz` + `episode_XXXXXX_media/{head,right_wrist}/rgb/*.jpg` + `metadata.json`，并带录制时的内容身份（`episode_XXXXXX_identity.json`），之后任何一项被改动都会被 curator 拒绝（`RAW_CHANGED_AFTER_RECORDING`）。元数据如实写 `episode_source = online_takeover`、`input_source = glove`、`episode_tags` 含 `dagger`、结束方式与确认方。**所有运行保留下来的 episode 累积在同一个 `raw/` 里**，编号接着往下排（每条 RAW 自带自己的任务指令）；想按任务分开，就在采集前把数据文件夹换掉。保留成功后工作副本的 `media/` 会被删掉（RAW 里已有同一批画面），`frames.jsonl` 等小文本文件留在原地。数据文件夹默认是扩容分区上的 **`/mnt/archive/projects/biyivla_dagger`**（约 288G 的 ProjectArchive 分区，`/mnt/archive` 开机自动挂载）：

- G7 面板显示“DAgger 数据保存位置：<文件夹>”，审查区块写明“保留后将保存到：<文件夹>/raw/episode_00000N.npz”，保留成功后状态行给出完整路径并带“复制路径”。
- 点“修改”可以输入绝对路径或从页面内的文件夹选择框里选（选择框里可以“新建文件夹”）。**应用**时服务端校验：绝对路径、已存在且是目录、当前用户可写、不在代码仓库工作树里、不是系统位置——任何一项不过都提示“**请检查您输入的路径是否正确**”（后跟具体原因），原目录继续有效；目标磁盘剩余不足 20 GB 时给提醒（不拒绝），`/mnt/archive` 没挂载时这个提醒会暴露它。
- `--dagger-data-dir <路径>` 是启动参数，优先于页面上应用过的目录（记录在 `data/dagger_data_dir.json`，模拟控制台用自己的 `data/dagger_data_dir.sim.json` 与默认目录 `data/g7_dagger_sim_data`）。
- keep 请求把当前文件夹带给 runner，runner 再校验一遍（绝对、存在、是目录、可写）；运行中把文件夹改错再点保留会被拒并提示同一句话，录制原样留在工作目录，改回正确路径后可重试。共享文件夹里若有上一次写盘中断留下的没有 npz 的 `episode_XXXXXX_media/`，保留会失败并点名那个目录，不会自动删除。

**丢弃 = 删除**：点丢弃（二次确认后）把 `episodes/<录制>/` 整个删除，只在 `<该次运行>/discarded/<录制>.json` 留一条几百字节的记录（时间、帧数、任务指令、结束方式），控制台日志记一行。删除中途失败会如实报告还剩什么，可以重试。

**没有审查就退出的录制**（急停、故障、终端 Ctrl-C、关闭控制台）**不会被归档也不会被删除**：它原样留在 `episodes/<录制>/`，控制台日志写明目录，页面给出事后归档命令；整理已完成、校验通过的录制用

```bash
python -m scripts.biyi_real.dagger_raw <该次运行的>/episodes/<录制目录> --raw-root <数据文件夹>/raw
```

即可补写（校验不通过的录制该命令会拒绝并给出原因）。

**让数据工程操作台处理这个文件夹**：在数据工程仓的 `ui.toml`（本机配置，本仓不改）里把数据文件夹或其上级加进 `allowed_raw_roots` 与 `allowed_data_roots`，并用批次名映射：

```toml
[run_overrides.biyivla_dagger]
raw_root = "/mnt/archive/projects/biyivla_dagger/raw"
```

### 4.6 离线排练（不接真机）

`scripts/biyi_web/dagger_loop_mock.py` 用假设备包住生产的控制循环（`--missing-g7`、`--stale-g7`、`--recorder-failure`、`--disconnect-after N` 注入故障）。它要导入 `sg100_teleop`，所以在真机环境里带着 AVP-SG100 仓库根启动：

```bash
PYTHONPATH=<AVP-SG100 仓库根> <真机环境的 python> -m scripts.biyi_web.dagger_loop_mock --socket <私有目录>/runner.sock --raw <录制目录>
```

控制台带 `--dagger-sim-socket <同一套接字>` 连接它；模拟控制台拒绝启动真实相机、模型与设备。排练走的就是正式的审查链：接管结束后页面上会出现同样的审查区块（包括保存位置行与文件夹选择框），点**保留**会把一条带合成标记的 RAW 写进模拟控制台自己的数据文件夹 `data/g7_dagger_sim_data/raw/`（发布器本来就会拒绝合成数据），与真机数据互不混合；丢弃同样会删除录制、留记录。只接手套与 SG100、不接臂的实物排练工具在 AVP-SG100 仓：`python -m sg100_teleop.run_g7_takeover_check`。

## 5. 效果评估页

点侧栏的“效果评估”进入 `http://127.0.0.1:7860/evaluation`，与控制台共用同一个网页服务；使用它不需要加载模型或连接硬件。按本次实际执行结果为六项分别选“是 / 否”，未执行或未完成的步骤选“否”：

| 评估步骤 | 权重 |
|---|---:|
| 机械手是否切换为抓取形态 | 10% |
| 机械手是否到达电机正上方 | 10% |
| 机械手是否成功抓取电机 | 25% |
| 机械手是否把电机抓到治具上方 | 20% |
| 机械手是否成功把电机放入治具 | 25% |
| 机械臂和机械手是否归位并恢复为初始姿态 | 10% |

**加权步骤成功率**是所有选“是”的步骤的权重之和（总权重 100%）；例如只有前四项成功时为 65%。六项全部成功，整次任务才记为成功（`task_success`）。权重定义在 `scripts/biyi_web/evaluation.py` 的 `STEP_CONFIG`。

点“计算并保存 JSON”后由后端重新计算并保存到 `data/evaluations/evaluation_<UTC时间>_<唯一ID>.json`（`schema_version = 2`：`id`、`evaluated_at`、`evaluation_type`（`manual`）、`model_family`、`checkpoint`、`mode`、`notes`、`steps`（每步的 id、名称、权重与是否成功）、`success_count`、`total_steps`、`success_rate`（0–1）、`success_rate_percent`（0–100）、`success_rate_definition`、`task_success`），每次评估独立保存。模型、checkpoint、推理模式与备注可选，页面会填入最近加载的模型配置。未保存的选择在离开或刷新后清空。

## 6. 标准推理与 RTC 模型服务

不经控制台、单独起模型服务（模型环境）：

```bash
# 标准推理
.venv/bin/python -m scripts.biyi.infer_pi05 --checkpoint-dir checkpoints/pi05_biyi_stage1/<run>/<step> --device cuda:0 --host 0.0.0.0 --port 8000
# RTC 推理：只改推理，不需要重新训练
.venv/bin/python -m scripts.biyi.infer_pi05_rtc --checkpoint-dir checkpoints/pi05_biyi_stage1/<run>/<step> --device cuda:0 --max-guidance-weight 5.0 --prefix-attention-schedule exp --host 0.0.0.0 --port 8000
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--checkpoint-dir` | 必填 | 含 `model.safetensors` 与 `assets/` 的 step 目录 |
| `--config-name` | `pi05_biyi_stage1` | 训练配置名；必须是 π0.5、模型动作 32 维、动作窗口 50 步 |
| `--device` | 自动 | 如 `cuda:0`、`cpu` |
| `--num-steps` | `10` | 采样步数 |
| `--host`、`--port` | `0.0.0.0`、`8000` | WebSocket 监听地址。本地联调建议 `--host 127.0.0.1`；远程部署时才用 `0.0.0.0`，并经受控内网、SSH 转发或防火墙限定访问——这个服务没有完备的鉴权 |
| `--default-prompt`、`--seed`、`--declared-grasp-mode` | 无 | 默认任务指令、随机种子、操作者为本 checkpoint 配置的抓握模式（只是声明，不是可信读数） |
| `--max-guidance-weight`、`--prefix-attention-schedule` | `5.0`、`exp`（另有 `linear`、`ones`、`zeros`） | 仅 RTC |

请求的观测是 17 维 `state`、`head` 与 `wrist` 两路图像和 `prompt`；响应的 `actions` 形状为 `[50, 17]`。

- **标准推理**：每个请求独立采样一块 50 步动作。
- **RTC 推理**：客户端在取新一块动作时，附上上一块里尚未执行的一段作为前缀（`rtc.action_prefix`、`prefix_horizon`），新块到达后丢掉与前缀等长的前几个动作再装上，用来平滑异步换块。首个请求没有前缀，按标准观测处理。RTC 平滑的是换块，不是控制频率；要保证上一块在新请求返回前不会用完。

### 6.1 不接真机的推理验收

只运行模型服务和合成请求，不运行真机客户端。先按 1.6 节确认 step 目录里的 `model.safetensors` 与 `assets/biyi_stage1/norm_stats.json` 都存在，起标准服务（`--host 127.0.0.1 --port 8000 --num-steps 10 --seed 0`，可加 `JAX_PLATFORMS=cpu`），再在另一个终端发一帧合成观测：

```bash
.venv/bin/python - <<'PY'
import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy

client = WebsocketClientPolicy(host="127.0.0.1", port=8000)
print(client.get_server_metadata())
observation = {
    "state": np.zeros(17, dtype=np.float32),
    "images": {
        "head": np.zeros((480, 640, 3), dtype=np.uint8),
        "wrist": np.zeros((480, 640, 3), dtype=np.uint8),
    },
    "prompt": "place the motor into the fixture",
}
actions = np.asarray(client.infer(observation)["actions"])
assert actions.shape == (50, 17), actions.shape
assert np.isfinite(actions).all()
print("WEBSOCKET_INFERENCE = PASS", actions.shape)
PY
```

合成图片与零状态只用于验证接口，不评价任务效果，绝不能把这段输出送给机器人。首次加载要做编译，比后续慢；超时先看服务端日志与显存。验收 RTC 时先停掉标准服务再起 RTC 服务，metadata 应显示 RTC；第一帧可以复用上面的观测，之后的前缀与对齐见本节上文。

### 6.2 备选运行时 `scripts/biyi_v2/`

`scripts/biyi_v2/` 是另一套自成一体的两个进程：模型环境加载本地 Policy 并提供 WebSocket 服务，AVP-SG100 环境运行真机客户端（不导入 Torch / JAX、不加载权重）。它复用第 7 节的相机、RM65、SG100 类与启动位姿，工位运动锁同样默认不取（`--station-lock` 显式要求），但没有 G7 接管、控制台与 hand hold；日常入口是第 3、6、7 节，这里只作备选。

```bash
# 模型环境，仓库根目录；原生基线把 --mode rtc 换成 --mode native
PYTHONPATH=.:src:packages/openpi-client/src .venv/bin/python -m scripts.biyi_v2.serve_policy \
  --checkpoint-dir checkpoints/pi05_biyi_stage1/<run>/<step> --mode rtc --device cuda:0 \
  --num-steps 10 --max-guidance-weight 10 --host 0.0.0.0 --port 8000
# 真机环境，同一仓库根目录
PYTHONPATH=.:packages/openpi-client/src <真机环境的 python> -m scripts.biyi_v2.run_pi05_real \
  --avp-root <AVP-SG100 仓库根> --server-host 127.0.0.1 --server-port 8000 \
  --head-serial <D455_SERIAL> --wrist-serial <D405_SERIAL> --prompt "<任务指令>" \
  --request-interval 10 --execution-horizon 10
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `serve_policy`：`--checkpoint-dir` | 必填 | 含 `model.safetensors` 与 `assets/` 的 step 目录 |
| `--mode`、`--device`、`--num-steps`、`--max-guidance-weight`、`--host`、`--port` | `rtc`、`cuda:0`、`10`、`10.0`、`0.0.0.0`、`8000` | 服务端；客户端从服务端元数据自动选择 native / RTC，无需改客户端 |
| `run_pi05_real`：`--request-interval`、`--execution-horizon` | `10`、`10` | 每多少个控制 tick 异步请求下一块；RTC 旧前缀的引导范围。两者分开 |
| `--control-hz`、`--initial-inference-delay`、`--max-control-steps` | `30.0`、`0`、`0` | 控制频率、首次推理前的等待、控制 tick 上限（`0` 直到 Ctrl-C） |
| `--prompt`、`--head-serial`、`--wrist-serial`、`--avp-root` | 必填、必填、必填、`/home/khan/AVP-SG100` | 与第 7 节同名参数含义相同；`--arm-ip` 等机器人参数的默认值也相同 |

行为：用户确认后采集最新观测并取得首个动作块，之后每 `request_interval` 个 tick 异步请求下一块；RTC 前缀是尚未执行的 17 维物理动作，在服务端用 checkpoint 的归一化后补到 32 维；预测延迟由上一轮完整请求的耗时估计。臂为弧度、手为 SG100 SDK-user 弧度，手部状态是已接受目标的 `checkpoint_command_proxy`，不是实测关节反馈。队列耗尽或臂后端停止时结束本次执行并关闭设备，不无限保留过期动作。这个入口会执行原有的启动位姿移动，不要与另一个占有同一设备的遥操 / 推理进程同时运行。

## 7. 独立真机客户端

不经控制台，直接把模型服务接到真机（真机环境）：

```bash
<真机环境的 python> -m scripts.biyi_real.run_pi05_real \
  --server-host 127.0.0.1 --server-port 8000 \
  --arm-ip 192.168.1.18 --hand-port /dev/ttyUSB0 \
  --head-serial <D455_SERIAL> --wrist-serial <D405_SERIAL> \
  --prompt "<训练数据中对应的任务指令>"
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--prompt`、`--head-serial`、`--wrist-serial` | 必填 | 任务指令、D455 与 D405 序列号 |
| `--server-host`、`--server-port` | `127.0.0.1`、`8000` | 模型服务 |
| `--camera-url` | 无 | 给出控制台地址时复用它的 RGB 采集，不再重复打开 RealSense |
| `--avp-root` | `/home/khan/AVP-SG100` | AVP-SG100 仓库根 |
| `--arm-ip`、`--arm-port`、`--hand-port`、`--hand-baudrate` | `192.168.1.18`、`8080`、`/dev/ttyUSB0`、`1000000` | RM65 与 SG100 |
| `--hand-sdk-dir` | AVP-SG100 的默认查找 | SG100 SDK 根目录 |
| `--open-loop-horizon` | `8` | 每块动作先执行多少步再发起下一次异步请求 |
| `--wrist-input-rotation-deg` | `180` | `{0,90,180,270}`，腕部帧在策略输入处顺时针旋转的角度 |
| `--hand-hold` / `--no-hand-hold`、`--hand-hold-release-ticks` | 开启、`5` | 手部保持：把 `thumb_j2` / `index_j2` 钉在示教的抓握预设上，直到策略给出张开的手 |
| `--max-control-steps` | `0` | 跑多少个 30 Hz 拍后停；`0` 表示直到 Ctrl-C |
| `--emergency-snapshot-dir`、`--station-lock` | `data/emergency_stops`、关 | 见第 2、4.4 节；`--no-station-lock` 被接受、是空操作 |
| G7 接管（一组） | — | `--g7-dagger`、`--glove-port`、`--glove-sdk-dir`、`--glove-baudrate`（921600）、`--closure-source`、`--closure-calibration`、`--closure-evidence`、`--aperture-neutral-mm`、`--aperture-active-mm`、`--dagger-mode`、`--dagger-socket`、`--dagger-raw` |

在原终端里：C 建立锚点，A 使能臂与手，数字键切抓握模式，D 撤权（进入无驱动力的 MODE_NULL），E 是 SG100 锁存急停，Ctrl-C 退出。正常退出走现有的 disable / stop / disconnect 流程；软件退出不替代物理急停。

走 G7 接管时追加（不给 `--g7-dagger` 时这些参数一律报错）：

```bash
  --g7-dagger --glove-port <G7 串口> --dagger-mode 5 \
  --closure-source aperture --aperture-neutral-mm 108.57 --aperture-active-mm 8.51 \
  --closure-evidence scripts/biyi_real/closure_evidence/right_g7v2_pinch_2026-12-15/closure-evidence.json \
  --dagger-socket <私有目录>/runner.sock --dagger-raw <接管录制目录>
```

`--dagger-socket` 的文件必须尚不存在；`--dagger-raw` 是接管 episode 的录制目录。这种启动方式没有网页面板，接管的开始、模式键、完成与结束走原终端按键。日常使用控制台，它会在每次启动真机客户端时自动拼好这些参数。

### 7.1 启动前必须知道的当前实现

**上面的命令会连接真实硬件，并且在等待 Enter 之前就会执行启动位姿运动。Enter 只控制之后的策略流使能，不是所有运动的总开关。** 由现场负责人确认下列条件后再运行：

- 启动位姿是代码里的预设（`run_pi05_real.py`）：手部 `thumb_j2 = -31°`、其余为 0；RM65 J1–J6 为 `[2.867, -105.170, 123.329, -10.844, -95.298, -73.636]°`，`rm_movej` 速度 25%。它不是对新场地、新设备安全性的确认。
- 客户端以 30 Hz 消费动作，RM65 后端维持自己的 100 Hz sender；默认执行新块的 8 行后异步请求下一块。
- `CheckpointSG100Backend` 把全部 11 个手部关节放在 active 集合里，不继承遥操的单轴验证 allowlist。
- 手部输出按客户端约定解释为 checkpoint 的 `SDK_user_rad`；训练数据、checkpoint 与现场标定必须匹配。RM65 的 state 是真实反馈，SG100 的 state 是最近已发送目标的 command proxy，不是已验证的手部实测反馈闭环。
- 手部驱动的 `OUTPUT_LIMIT` 来自 AVP-SG100 的驱动配置（`DEFAULT_OUTPUT_LIMIT = 1.5`）；环境安装不验证接触力、堵转保护或固件限流效果。
- 同一时刻不能有其他 teleop / 推理进程控制同一台机械臂和手；空旷工作区、有人值守的物理急停是前提。

## 8. 训练

### 8.1 模型与数据

训练配置 `pi05_biyi_stage1`（`src/openpi/training/config.py`）：

| 项 | 值 |
|---|---|
| 模型 | π0.5（`pi05=True`），模型动作维数 32，动作窗口 50 步 |
| 数据 | `LeRobotBiyiVLADataConfig`，仓库 `BIYI_DATASET_REPO_ID`，本地根 `BIYI_DATASET_LOCAL_ROOT`，训练 episode `BIYI_TRAIN_EPISODES`，prompt 取自 task |
| 优化 | AdamW（0.9 / 0.95，eps 1e-8，weight decay 0.05），梯度裁剪 1.0；峰值学习率 2.5e-5、衰减到 2.5e-6，预热 `BIYI_WARMUP_STEPS`（默认 1000） |
| 规模默认 | batch 32、10000 步、每 4000 步保存、seed 42、bfloat16；启动脚本会按 profile 覆盖 |
| 校验与早停 | 验证集 `BIYI_VAL_DATASET_LOCAL_ROOT`，批大小 `BIYI_VAL_BATCH_SIZE`（16），抽帧步长 `BIYI_VAL_FRAME_STRIDE`，保留 checkpoint 数 `BIYI_VAL_KEEP_CHECKPOINTS`，验证步数与 episode 数 `BIYI_VALIDATION_STEPS` / `BIYI_VAL_EPISODES`，早停 `BIYI_EARLY_STOP_PATIENCE`（3）与 `BIYI_EARLY_STOP_MIN_DELTA`（1e-4） |
| 基座 | `BIYI_BASE_CHECKPOINT_DIR`（默认 `./checkpoints/pi05_base_pytorch`） |
| 记录 | W&B 项目 `BIYI_WANDB_PROJECT`（默认 `BiyiVLA-Stage1`） |

**17 → 32 → 17**（`src/openpi/policies/biyivla_policy.py`）：策略的输入是 17 维状态、`head` 与 `wrist` 两路图像；进入模型前，状态与 17 维动作被补零到模型要求的 32 维（`src/openpi/transforms.py` 的 `PadStatesAndActions`，模型输入变换的最后一步），模型输出的 32 维动作在反归一化之后截取前 17 维作为物理动作（`PHYSICAL_DIM = 17`）。头部图像送入模型的 `base_0_rgb`，腕部图像送入 `left_wrist_0_rgb`；本仓没有第二个腕部相机，模型的 `right_wrist_0_rgb` 用零图像填充并屏蔽，绝不复制头部画面。

**50 步动作窗口**：一次推理返回一块 `[50, 17]` 的动作；训练样本同样是 50 步的窗口。

**clean 数据的监督**：`stage1_loss`（`src/openpi/training/torch_objective.py`）不带标签时是 `[批, 50, 32]` 每个元素损失的平均——补零的 padding 维也照原样参与监督。带标签时是带标签元素的平均；一条 clean 示范在每个元素上都有标签，所以单独看它与不带标签的结果完全相同。每个有效监督元素权重为 1，没有任何重新加权。

**DAgger 专家掩码**：真机 DAgger 数据集每帧带 `expert_action_mask`（`bool[17]`），标出这一帧里由人驱动的手部关节。loader 为每个窗口构造标签：clean 示范在每一步的每个元素上都有，接管只在它记录了纠正的手部关节上有；臂的六维在接管行里永远不是专家标签（那是策略的命令），接管行的模型 padding 必须是零，没有标签的接管窗口不会进批次；被排除的元素用与样本无关的噪声顶替。损失只落在带标签的元素上。读取前逐记录核对布局、记录与来源（`check_layout`、`check_records`、`check_provenance`）。

**训练数据混合**：设置 `BIYI_DAGGER_LOCAL_ROOT` 后，`DaggerSource`（`repo_id` 默认 `PPPPPilot/BiyiDAgger`，`repeat` 默认 1）把真机 DAgger 数据集的窗口与基础示教窗口放进同一个数据集；训练只读冻结过的快照（`checkpoint_store freeze-dagger`）。混合权重不变：`BIYI_DAGGER_REPEAT`（默认 1）、默认 shuffle、默认采样器、损失为全部有效监督元素的均值；没有来源过采样，没有 4× 权重，不强制每个 batch 含 DAgger。每个 DAgger 窗口每个 epoch 出现 1 次（`repeat=k` 则 k 次），batch 里 DAgger 行的比例就是 shuffle 给出的窗口比例；来源权重是 1 和 1。

当前每个有效监督元素等权。在 32 个完整 clean 窗口与一个三步 PINCH 窗口的示例中，DAgger 有效监督元素约占 0.012%。固定输入的 CPU 替身模型实验测得其梯度投影占比约为 0.11%。该实验不能预测正式模型或真实训练中的梯度贡献。

| 示例（一个 batch） | clean 窗口 | DAgger 窗口 | clean 元素 | DAgger 元素 | DAgger 占有效元素 | 梯度投影占比（替身） |
|---|---:|---:|---:|---:|---:|---:|
| 32 个 clean 窗口 + 一个三步 PINCH 窗口 | 32 | 1 | 51,200 | 6 | 0.01172%（约 0.012%） | 约 0.11% |

### 8.2 启动脚本与 profile

入口是 `scripts/biyi/train_pi05_stage1.sh <profile>`，正式训练由它转给 `scripts/biyi/train_pi05_fft.py`（版本化配方），底层是 `scripts/train_pytorch.py pi05_biyi_stage1 …`。

| profile | 作用 |
|---|---|
| `auth-check` | 只检查 HF 与 W&B 的登录 |
| `preflight` | 只读的正式训练前检查：存储、内存、数据与统计量指纹、基座、学习率计划、HF / W&B 认证；不启动训练 |
| `compute-stats` | 由冻结的训练划分计算归一化统计量 |
| `local-smoke` | 本机冒烟：batch 1、2–10 步；其中的早停冒烟在 CPU 上跑，训练部分用训练器的默认设备。是真实的全参数训练、优化器与保存检查，不是轻量导入测试 |
| `gpu-smoke` | 真实显卡上的 2–10 步前向、反向、优化器与保存冒烟（W&B 关闭，单独的运行名） |
| `h20-smoke` | H20 上的冒烟：batch 32、30 步（20–50 的偶数）、2 卡 torchrun，连跑两遍（第一遍到“总步数 − 10”，第二遍 `--resume` 到总步数） |
| `train` | 正式训练：batch 32，必须给 `BIYI_EXP_NAME` 与 `BIYI_NUM_TRAIN_STEPS`（至少 10），每 1000 步保存；`BIYI_RESUME=1` 续训 |

除 `auth-check` 外都需要 `BIYI_DATASET_REPO_ID`、`BIYI_DATASET_LOCAL_ROOT`、`BIYI_ASSETS_BASE_DIR`、`BIYI_CHECKPOINT_BASE_DIR`。常用可选变量：`BIYI_PYTHON`、`BIYI_TORCHRUN`、`BIYI_NUM_GPUS`（`auto` 取解释器可见的全部显卡）、`BIYI_BATCH_SIZE`、`BIYI_NUM_WORKERS`、`BIYI_EXP_NAME`、`BIYI_SAVE_INTERVAL`、`BIYI_WARMUP_STEPS`、`BIYI_KEEP_PERIOD`、`BIYI_LOG_INTERVAL`、`BIYI_WANDB_PROJECT`、`BIYI_FORMAL_RECIPE`、`BIYI_CHECKPOINT_STEPS`、`BIYI_RESUME`。脚本选项：`--dry-run`、`--checkpoint-step(s)`、`--dataset-root`、`--dataset-revision`、`--exp-name`、`--num-train-steps`、`--batch-size`、`--num-gpus`、`--recipe`、`--persistent-root`。

规则：

- 全局 batch 必须为正且能被显卡数整除；一块显卡直接用 Python，多块用同一解释器的 `torch.distributed.run`。没有梯度累积。
- 显存冒烟必须在**实际分配到的硬件**上做，并与正式运行用相同的显卡数、全局 batch、数据、统计量与代码提交；冒烟为每个 rank 写 `memory_smoke_rank<N>.json`。首次 AdamW 状态分配另占显存，前向正常不代表优化器不 OOM；短暂冒烟不保证长运行的内存与存储余量。
- 生效的设置冻结在 `run_manifest.json`；续训时修改设置会被拒绝。换一种配方或实验要新的实验名，不要用新的统计量去续旧的优化器状态。当前 Stage-1 优化器分组与更早的单组 / 旧两组状态不兼容，旧的 `optimizer.pt` 不能直接续训。
- 运行目录是 `$BIYI_CHECKPOINT_BASE_DIR/pi05_biyi_stage1/$BIYI_EXP_NAME`；新建时目录必须不存在。正式实验名不能与冒烟实验名（`local_smoke*`、`h20_memory_smoke*`、`gpu_memory_smoke*`）相同。
- `--dry-run` 需要显式的显卡数，不导入 torch、不探测 CUDA、不建目录、不认证、不启动训练。
- 启动脚本底层调用的模块是 `"$BIYI_PYTHON" -m scripts.biyi.train_pi05_fft {plan,preflight,train}`：`plan`（默认）只读地给出计划；`train`、`preflight` 加 `--from-stage1-env` 时沿用 shell 的环境变量与配方，否则要用 `--dataset-revision` 并可用 `--recipe`、`--num-gpus`、`--batch-size`、`--dataset-root`、`--exp-name`、`--num-train-steps`、`--checkpoint-step(s)`、`--resume` 显式指定。日常用上面的 shell 入口即可。
- 当前 PyTorch trainer 不会因为设置了 `keep_period` 就自动轮转清理 checkpoint；事先规划保存次数并留意 `df -h`。

### 8.3 登录、数据集与统计量

正式训练会检查 Hugging Face 的身份与数据集权限、在线的 W&B 权限；只做本地推理不需要 W&B。本仓锁定的 Hub 是 0.32.3，命令是 `huggingface-cli`（没有 `hf`），不要为了命令名称升级依赖。凭据在交互提示里输入，不要写进 Git、README、命令参数或共享日志；也可以由团队的 secret 管理注入 `HF_TOKEN`、`WANDB_API_KEY`。

```bash
.venv/bin/huggingface-cli login
.venv/bin/huggingface-cli whoami
.venv/bin/wandb login
export BIYI_DATASET_REPO_ID='PPPPPilot/BiyiVLA'          # 团队冻结的数据集仓库
bash scripts/biyi/train_pi05_stage1.sh auth-check
```

数据集是 LeRobot v2.1 路径：`observation.state`、`action` 均为有限的 `float32[17]`；含 `observation.images.head` 与 `observation.images.wrist`；有 `meta/info.json`、`meta/episodes.jsonl`、`meta/tasks.jsonl`、完整的 Parquet 与视频文件；task 里是采集时的实际任务指令。下载冻结的版本（revision 必须是团队冻结的 commit，不是随时变化的 `main`；首次用新的数据集目录）：

```bash
export BIYI_DATASET_REVISION='<数据集的完整 40 位 commit>'
export BIYI_DATASET_LOCAL_ROOT="$BIYI_ROOT/datasets/$BIYI_DATASET_REVISION"
.venv/bin/python - <<'PY'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id=os.environ["BIYI_DATASET_REPO_ID"],
    repo_type="dataset",
    revision=os.environ["BIYI_DATASET_REVISION"],
    local_dir=os.environ["BIYI_DATASET_LOCAL_ROOT"],
)
PY
```

一个快照同时含 train / validation 时，用 `BIYI_TRAIN_EPISODES` 给出完整、冻结的原始训练 episode ID（逗号分隔）；只有 `meta/info.json` 的 train split 覆盖全部 episode 时才可省略。确认 state / action 的单位、坐标系与部署的 checkpoint 一致。

基座必须是团队已验证的那一份，预检（`scripts/biyi/preflight_pi05_stage1.py`）核对固定的大小与 SHA256：`model.safetensors` 为 7,233,650,408 字节，SHA256 `dbcbe3ea978ce1d6f791582fa034e7ece8a41feaad2d3c9a5b014c1938610e2a`（`BIYI_BASE_WEIGHTS_SHA256` 可覆盖）。不一致时排查来源或传输完整性，不要修改校验常量绕过检查；`BIYI_BASE_CHECKPOINT_DIR` 指向目录，不是单个文件：

```bash
sha256sum "$BIYI_BASE_CHECKPOINT_DIR/model.safetensors"
```

`compute-stats` 只由选定的 train split 计算统计量（包含最后不足一个 batch 的数据），成功后生成：

```text
$BIYI_ASSETS_BASE_DIR/pi05_biyi_stage1/biyi_stage1/
├── norm_stats.json
└── stage1_train_stats_manifest.json
```

manifest 记录数据集 ID、本地路径、训练 episode、帧数与元数据 / 统计哈希。迁移数据路径或更换 split 之后要重新核对并计算；不要复用少量 episode 的冒烟统计量做正式训练。

### 8.4 正式训练的顺序

```bash
export BIYI_PYTHON="$PWD/.venv/bin/python"
export BIYI_RUN_ROOT=/mnt/persistent/biyivla
export BIYI_PERSISTENT_ROOT="$BIYI_RUN_ROOT"       # checkpoint_store 用的持久根
export BIYI_STORAGE_MODE=persistent
export BIYI_DATASET_REPO_ID=PPPPPilot/BiyiVLA
export BIYI_DATASET_REVISION=<数据集的完整 40 位 commit>
export BIYI_DATASET_LOCAL_ROOT="$BIYI_RUN_ROOT/datasets/$BIYI_DATASET_REVISION"
export BIYI_TRAIN_EPISODES="$(seq -s, 0 99)"
export BIYI_BASE_CHECKPOINT_DIR=/mnt/persistent/base/pi05_base_pytorch
export BIYI_ASSETS_BASE_DIR="$BIYI_RUN_ROOT/assets"
export BIYI_CHECKPOINT_BASE_DIR="$BIYI_RUN_ROOT/checkpoints"
export BIYI_FORMAL_RECIPE="$PWD/scripts/biyi/configs/pi05_biyi_100ep_fft_v1.json"
export BIYI_EXP_NAME=pi05_biyi_100ep_fft_v1
export BIYI_NUM_GPUS=1 BIYI_BATCH_SIZE=1 BIYI_NUM_WORKERS=0
export BIYI_NUM_TRAIN_STEPS=10000 BIYI_SAVE_INTERVAL=1000

# 1. 冻结不可变的数据集，并只由训练划分计算统计量（不要复用五条 episode 的冒烟修订）
"$BIYI_PYTHON" -m scripts.biyi.checkpoint_store freeze-dataset --persistent-root "$BIYI_PERSISTENT_ROOT" --revision "$BIYI_DATASET_REVISION"
bash scripts/biyi/train_pi05_stage1.sh compute-stats
# 2. 只在 CPU 上预览命令
bash scripts/biyi/train_pi05_stage1.sh train --dry-run
# 3. 在实际分配到的显卡上做内存冒烟；换显卡型号、batch、代码提交、数据或统计量都要重做
BIYI_EXP_NAME=gpu_memory_smoke_v1 BIYI_NUM_TRAIN_STEPS=3 BIYI_SAVE_INTERVAL=2 bash scripts/biyi/train_pi05_stage1.sh gpu-smoke
# 4. 预检：核对每个 rank 的内存回执、存储、数据、统计量、基座、计划与认证；不启动训练
bash scripts/biyi/train_pi05_stage1.sh preflight
# 5. 以上都通过后才正式启动
bash scripts/biyi/train_pi05_stage1.sh train
BIYI_RESUME=1 bash scripts/biyi/train_pi05_stage1.sh train     # 续训：同一配方、同一来源、已有 W&B ID
```

正式启动前应看到 `TRAINING_RECIPE_GATE = PASS`，HF / W&B 认证与数据 / 统计量 / 基座检查通过。不要仅因训练 loss 下降就认定可以安全部署真机。续训要恢复原来的全部数据、模型、目录、步数与 batch 设置，并要求运行目录里已有 `wandb_id.txt`；冒烟目录不能当正式运行续训。

上面的例子是 100 条 episode 的历史配方。`train_pi05_fft` 会读取快照的 `meta/info.json` 与 `meta/episodes.jsonl`，检查 episode ID 连续、长度为正且总和等于 `total_frames`；快照里的全部 episode 都参与训练，解析出的 episode 数、帧数、revision 与保存计划写进 `plan.recipe` 并冻结进 run manifest，续训要求同一身份与计划。历史 JSON 配方只是模板与实验记录，其旧帧数不约束新数据。换新数据集时冻结数据、重新计算统计量，并 `unset BIYI_TRAIN_EPISODES`，不要让旧的 `0..99` 只选中新快照的一部分。

### 8.5 存储、备份、验证与早停

存储分三层：(1) GitHub——代码、版本化配方、测试与存储工具，不放权重、数据或密钥；(2) 操作者声明的持久盘，或“运行盘 + 独立持久备份”——完整的模型、优化器、元数据、norm stats、run manifest 与 W&B ID，可追溯数据集 revision、源码 commit、基座、norm stats 与锁文件的哈希；(3) 私有 **Model** 仓库 `PPPPPilot/BiyiVLA-pi05-checkpoints`——经 `checkpoint_store pack / verify / upload` 验收的推理发布版本；冒烟 checkpoint 永远不算正式归档。任何一层都不做自动清理。

`BIYI_STORAGE_MODE` 是操作者的显式声明：`persistent`（训练目录本身在持久盘上）或 `backup`（运行盘 + 由 `BIYI_BACKUP_ROOT` 指定的、单独挂载的持久目的盘）。目录名证明不了持久性：`/content`、`/tmp`、共享内存路径不满足要求。网关检查路径分离、写入 / 读回 / 拷贝的校验和、文件落盘与目的文件系统的设备身份；卸载或变更失败会让保存停止，而不是默默接受未核实的备份。它证明不了云厂商的保留策略、未来的配额，或持久服务本身被删后的恢复，这些要操作者自己确认。

`backup` 模式下每次完成的保存都会同步做白名单备份，对拷贝算哈希并读回之后才返回成功。只有**已核实完成的备份**在运行环境突然丢失后可恢复，未保存的步与被打断的拷贝可能丢失；目的盘满或断开会让 trainer 报错（torchrun 终止其他 rank）；多卡的备份等待默认 3600 秒（`BIYI_DDP_TIMEOUT_SECONDS` 可调）。备份布局：

```text
$BIYI_BACKUP_ROOT/pi05_biyi_stage1/<实验名>/step-1000/
  backup_manifest.json  run_manifest.json  train_stats_manifest.json  wandb_id.txt
  1000/{model.safetensors, optimizer.pt, metadata.pt, checkpoint_manifest.json}
  1000/assets/biyi_stage1/norm_stats.json
```

恢复到**新的**运行目录（先恢复同一份代码、基座、冻结数据集与匹配的统计量；命令不反序列化 optimizer / metadata，也不覆盖已有运行）：

```bash
"$BIYI_PYTHON" -m scripts.biyi.training_runtime restore-backup \
  --backup "$BIYI_BACKUP_ROOT/pi05_biyi_stage1/$BIYI_EXP_NAME/step-1000" \
  --run-dir "$BIYI_CHECKPOINT_BASE_DIR/pi05_biyi_stage1/$BIYI_EXP_NAME" \
  --assets-base-dir "$BIYI_ASSETS_BASE_DIR" --dataset-root "$BIYI_DATASET_LOCAL_ROOT"
BIYI_RESUME=1 bash scripts/biyi/train_pi05_stage1.sh preflight     # 在目标硬件上重做 gpu-smoke 后
BIYI_RESUME=1 bash scripts/biyi/train_pi05_stage1.sh train
```

给出 assets 与 dataset 路径时会校验全部冻结数据集文件、恢复 norm stats，并只改写统计量指纹里的 `local_root`；原有的 run manifest 与归档的统计来源保持逐字节不变，冲突的 assets 会被拒绝。`scripts.biyi.training_runtime` 的子命令：`gpu-count`、`check-storage`、`restore-backup`、`launch`（供启动脚本使用）。

**完整验证与早停（单卡）**：PyTorch trainer 可以在留出划分上评估，并在连续若干次验证没有明显损失改善时停止。两个划分的根目录都要含 TestVLA 的 `split_manifest.json`，来源 episode ID 不得重叠；验证复用训练划分的归一化统计，`BIYI_VAL_FRAME_STRIDE` 按 episode 抽帧以缩小评估网格。task-1 划分（500 条训练、100 条验证）的设置示例：

```bash
export BIYI_DATASET_LOCAL_ROOT=/path/to/task1_split/train
export BIYI_VAL_DATASET_LOCAL_ROOT=/path/to/task1_split/val
unset BIYI_TRAIN_EPISODES
export BIYI_VAL_EPISODES=100 BIYI_MAX_EPOCHS=3 BIYI_BATCH_SIZE=16 BIYI_NUM_GPUS=1
export BIYI_NUM_TRAIN_STEPS=74913 BIYI_WARMUP_STEPS=1000
export BIYI_VAL_BATCH_SIZE=16 BIYI_VAL_FRAME_STRIDE=16 BIYI_VAL_KEEP_CHECKPOINTS=3
export BIYI_EARLY_STOP_PATIENCE=3 BIYI_EARLY_STOP_MIN_DELTA=0.0001
export BIYI_VALIDATION_STEPS=12486,24971,37457,49942,62428,74913
export BIYI_CHECKPOINT_STEPS="$BIYI_VALIDATION_STEPS" BIYI_SAVE_INTERVAL=74913
export BIYI_EXP_NAME=pi05_biyi_task1_bs16_ep3_es_v1
```

`local-smoke`、`gpu-smoke`、`h20-smoke` 在模型冒烟之前先跑早停的控制流冒烟（`--dry-run` 不执行）：用合成的单参数模型与精确的验证损失平台走一遍真实的训练循环、评估、保存、最优选择、清理与完成后的续训保护；patience 3 应在第 4 次验证停止并保留恰好 3 个完整 checkpoint。它不证明 π0.5 的显存或任务精度。可单独运行：`"$BIYI_PYTHON" -m scripts.biyi.early_stopping_smoke --device cpu --report <JSON 路径>`（`BIYI_EARLY_STOP_SMOKE_REPORT` 是各 smoke profile 的报告路径）。

### 8.6 checkpoint 生命周期

`scripts/biyi/checkpoint_store`（只依赖标准库，可在没有 torch 的环境里用）：

| 子命令 | 作用 |
|---|---|
| `freeze-dataset --persistent-root … --revision …` | 冻结不可变的数据集快照 |
| `freeze-dagger --snapshot <目录> [--previous <上一份快照>]` | 冻结真机 DAgger 数据集快照；之后只能追加接管，不能改动或丢掉已训练过的 |
| `seal --run-dir … --step …` | 封存一个已完成的 step |
| `pack --run-dir … --step … --acceptance … --output … [--include-optimizer]` | 连同验收证据打成包 |
| `verify --bundle …` | 核对一个包 |
| `upload --bundle … --confirm '<仓库>:<实验名>:<step>:<inference 或 resume>'` | 上传到私有 HF 模型仓库；是单独、显式的外部写操作，没有默认自动上传 |
| `download --persistent-root … --revision … --prefix … --output …`、`restore --bundle … --persistent-root …` | 跨机恢复 |

### 8.7 归一化校准（可选）

`BIYI_NORM_CALIBRATION=biyi_fulltraj_v1` 是显式开启的策略：保留整条初始、锁定任务与返回轨迹，物理 17 维弧度、动作符号、50 步窗口、padding、分词器、模型与流匹配损失都不变，不裁剪、不清零目标。分位数区间低于配置下限、或训练集极值归一化后超出配置幅度的维度会被校准：默认 0.2 rad / 3.0 是显式的任务设置，3.0 触发的是**扩展**而不是裁剪；触发后的边界同时包住原分位数与完整训练极值。配置：`BIYI_NORM_CALIBRATION_CONFIG`（如 `scripts/biyi/configs/task1_normcal_v1.json`），并用新的实验名与新的 `BIYI_ASSETS_BASE_DIR`，不要续训旧的优化器。`compute_stage1_norm_stats` 及其纯数值入口接受 `--calibrate` 与 `--calibration-config`；`python -m scripts.biyi.audit_normalization --train <训练集> --val <验证集> --assets <统计量目录> --output <审计.json>` 做只读的全轨迹审计。

## 9. 跨仓接口

| 仓库 | 与本仓的关系 |
|---|---|
| `AVP-SG100`（分支 `Biyi`） | 真机客户端与控制台经 `--avp-root` 导入 `sg100_teleop`（驱动、相机、工位运动锁、手部重定向）；G7 接管写出的 RAW 用它的校验器核对；`source_contract.py` 三仓各存一份、逐字相同 |
| `heymandex-vla-data-engineering`（分支 `Biyi`） | 产出训练用的 LeRobot v2.1 数据集（HF `PPPPPilot/BiyiVLA`）与真机 DAgger 数据集（HF `PPPPPilot/BiyiDAgger`）；消费本仓 G7 接管录下的 RAW；本仓的 `.venv` 在数据电脑上兼作它的 `lerobot_python` |
| `TestVLA`（可选） | 控制台里的 g05 模型：`--g05-root`、`--g05-checkpoint-root`、`--g05-python` |

数据约定：17 维状态与动作的顺序是 RM65 六个关节在前、SG100 十一个关节在后，手部为 SG100 SDK-user 弧度；采集与 RAW 里的相机角色是 `head` 与 `right_wrist`，LeRobot 数据集里的图像特征是 `observation.images.head` 与 `observation.images.wrist`；数据工程导出时腕部帧转了 180°，本仓只在策略输入处转回。

## 10. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `uv: command not found` | 当前终端没有 `$HOME/.local/bin`；重新加载 shell 或显式设置 PATH |
| Python 不是 3.11，或调用的是别的环境 | 模型环境固定 Python 3.11；检查所用解释器路径，不混用真机解释器 |
| 找不到 `openpi` / `openpi_client` | 是否在正确的仓库里 `uv sync --frozen` 过；不要调用另一份 openpi 的 `.venv` |
| `torch.cuda.is_available()` 为 False | 检查驱动、GPU 可见性、实际使用的 Python 与 Torch 构建；`nvidia-smi` 正常不单独保证 Python 里 CUDA 正常 |
| `CUDA error: no kernel image is available for execution on the device` | 这块显卡的架构不在锁定的 torch 2.7.1（CUDA 12.6 构建）预编译内核的支持范围内，RTX 50 系列的笔记本（如 RTX 5090）就是这样：`is_available()` 为 True，但第一次真正启动核函数（1.4 节验收里的矩阵乘）就失败。锁定的环境在这种机器上只能用 CPU（推理 `--device cpu`），推理与训练放到受支持的显卡（如 H20）上；不要为此升级 torch，那会偏离锁文件 |
| 树内测试长时间不动，`$OPENPI_DATA_HOME` 下出现 `.partial` 目录 | 上游测试在下载 checkpoint 或数据集（`policies/policy_test.py`、`models/*_test.py`、`training/data_loader_test.py::test_with_real_dataset`）。本机不做这类验证时用第 11 节“不需要外网”的那条命令；中断留下的 `.partial` 目录可以删掉 |
| JAX 抢占显存或 CUDA 库冲突 | PyTorch 流程先设 `JAX_PLATFORMS=cpu`；检查外部 Conda / CUDA 的库路径污染，不要无差别重装 CUDA |
| Transformers 报 AdaRMS、cache 相关错误 | 版本必须是 4.53.2；重新复制并逐文件 `cmp` 核对补丁 |
| TorchCodec / FFmpeg 动态库加载失败 | 检查 FFmpeg 与 Python 包是否使用兼容库；不要盲目升级 Torch 或视频包 |
| tokenizer 首次启动失败 | 检查 GCS 网络、`OPENPI_DATA_HOME` 写权限与磁盘；离线机器先按 1.4 节缓存 |
| `hf` 命令不存在 | 本仓锁定的 Hub 是 0.32.3，用 `huggingface-cli`；不要为此升级依赖 |
| `norm_stats` 缺失或形状不是 17 维 | 推理：检查 checkpoint 的 `assets/biyi_stage1/`；训练：核对数据 split 与 stats manifest |
| 基座 SHA256 不匹配 | 用了不对的 converted base 或传输不完整；不要绕过校验 |
| 正式预检认证失败 | 运行 `auth-check`；检查 HF 数据集读权限、W&B 登录与在线模式；别在日志里打印 token |
| smoke 前向正常但优化器 OOM | 首次 AdamW 状态分配另占显存；下调全局 batch 后重做完整的保存 / 恢复冒烟 |
| checkpoint 占满磁盘 | trainer 没有自动轮转；事先规划保存次数并看 `df -h`，不要自动删除未备份的 checkpoint |
| WebSocket 长时间等待或被拒绝 | 确认服务已就绪、host / port 与防火墙；模型首次加载较慢；不要同时绑定两个 8000 端口的服务 |
| “推理端口 8000 已被占用，请停止已有服务” | 有别的进程占着模型服务端口。控制台自己起模型服务，不要手动另开；它不会终止外部进程 |
| “请先加载 checkpoint 并等待模型就绪” | 连接机器人前要先在页面上加载模型 |
| `keepalive ping timeout` | 更新代码前已运行的模型进程不会更新；停止并重新加载模型服务，只刷新网页没用 |
| 首块动作很久才到 | 首次请求要做 PyTorch 编译与 AUTOTUNE，模型服务显示就绪后仍要等首块动作 |
| `rm_movej -> 1` | 机械臂控制器拒绝初始运动（参数或设备状态错误），是设备问题，不会自动重试 |
| SG100 SDK 找不到或映射文件缺失 | 显式传 `--hand-sdk-dir`；检查头文件、平台 `.so` 与右手角度表，而不是只拷 Python 文件 |
| 相机 / 串口被占用 | 关闭其他 viewer、recorder、teleop；同一硬件只能有一个命令发送方 |
| 控制台拒绝 G7 启用 | 控制台要以 `--dagger-live` 启动；缺 / 过期的 G7 帧、断连、失去网页心跳、录制失败都会拒绝启用或锁存故障 |
| 接管起不来，提示没有证据记录 | `--closure-evidence` 缺失、来源或端点与本次不一致、回放报告与记录的哈希不符；按 4.1 重新生成记录 |
| 没有接管的起始模式 | 给控制台 `--dagger-mode {1,2,3,5,6}` 或在页面选“G7 接管起始模式”；4 不能用于手部接管 |
| 接管后不自动结束 | 对照 4.3：臂没回初始位、Mode 2 没生效、回执与请求对不上，或测量存在但读数不可用；页面会写明缺哪一项 |
| 提示工位没有预置（`…/station-v1/lock is missing`） | 只有显式 `--station-lock` 才取锁；取锁时要求本机已由工位管理员预置。默认不取锁，无此提示 |
| 数据工程导出排除 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT` | 接管以“会话确认 + 回执”结束，属于正常现状；在数据工程操作台里逐条现场确认后导出 |
| 训练时 hand hold 干扰接管 | `--g7-dagger` 下 hand hold 已强制关闭；控制台默认不勾 |

## 11. 离线验证

下面的命令都不连接真机。其中“模型环境里的树内测试”一条包含上游 openpi 的整模型测试，并且有几个上游测试会从外网下载 checkpoint 与数据集（写到 `$OPENPI_DATA_HOME`，默认 `~/.cache/openpi`）；不开外网、不跑整模型时用紧随其后的那一条。

```bash
# 控制台与真机客户端的测试（真机环境；模拟相机、临时 WebSocket 服务与模拟子进程）
PYTHONPATH=src:packages/openpi-client/src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  <真机环境的 python> -m pytest scripts/biyi_web/server_test.py scripts/biyi_web/model_catalog_test.py \
  scripts/biyi_web/websocket_inference_test.py scripts/biyi_real/emergency_stop_test.py \
  scripts/biyi_real/runtime_test.py scripts/biyi_real/checkpoint_hand_backend_test.py -q
# 页面交互检查（需要 Node.js）
node --test scripts/biyi_web/frontend_test.cjs scripts/biyi_web/evaluation_frontend_test.cjs
# RTC 数值与维度检查（模型环境）
JAX_PLATFORMS=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest -q src/openpi/models_pytorch/rtc_test.py src/openpi/policies/biyivla_rtc_policy_test.py
# 训练侧不依赖 torch 的测试（CI 的 offline-lifecycle 作业跑的就是这两组）
.venv/bin/python -m unittest scripts.biyi.checkpoint_store_test scripts.biyi.training_runtime_test -q
# 模型环境里的树内测试（全部；含上游的整模型测试与需要外网下载的测试）
.venv/bin/python -m pytest src/openpi scripts/biyi -q
# 同一套里不需要外网、不跑整模型的部分
.venv/bin/python -m pytest -q --ignore=src/openpi/models --ignore=src/openpi/shared/download_test.py \
  --ignore=src/openpi/policies/policy_test.py \
  --deselect src/openpi/training/data_loader_test.py::test_with_real_dataset src/openpi scripts/biyi
# 训练脚本语法
bash -n scripts/biyi/train_pi05_stage1.sh
```

CI（`.github/workflows/`）：向 `main` 推送或提 PR 时跑 `pre-commit`（`uv-lock`、ruff 0.8.6 `--fix`、ruff-format，行宽 120）；改动 `scripts/biyi/**`、`scripts/train_pytorch.py`、`src/openpi/training/config.py` 时另跑 `biyi-portable-training` 的 `offline-lifecycle` 作业（Python 3.11：`bash -n` 与 `compileall`、上面的两组 unittest）；提 PR 另跑 `test`（`uv sync --all-extras --dev` 后 `pytest --strict-markers -m "not manual"`）。G7 接管链的离线排练见 4.6。

安装或迁移后的验收清单（见 1.4、6.1、8.3、8.4）：模型侧——锁文件与 Python 3.11、核心包版本符合 1.2 节；Transformers 补丁逐文件一致、GPU / BF16 运算通过；tokenizer 已缓存；推理 checkpoint 与它自己的 norm stats 完整；合成 WebSocket 请求返回有限的 `(50, 17)` 动作；用 RTC 时另核对 metadata 与前缀时序。训练侧——基座的大小与 SHA256 匹配；数据集版本与 train split 已冻结；train-only stats 与 manifest 校验通过；HF / W&B 认证通过；冒烟覆盖优化器分配与保存 / 恢复并留有显存 / 磁盘余量。真机部署另行记录机器人 / 相机 / SDK 版本、标定、启动位姿、允许输出与现场安全验收——环境装好、单元测试通过不等于真机可以安全执行。

## 12. 保留的上游文档

以下文件来自上游 openpi，未被本仓改写，继续随仓保留：

- `CONTRIBUTING.md`
- `docs/docker.md`、`docs/norm_stats.md`、`docs/remote_inference.md`（上游的 Docker 安装、归一化统计、远程推理协议说明；`remote_inference.md` 是本仓 WebSocket 模型服务的协议来源）
- `examples/*/README.md`（上游的 ALOHA、DROID、LIBERO、UR5、simple_client 示例；`examples/droid/README_train.md` 被 `data_loader.py` 的注释引用）
- `docs/experiments/2026-10-28-stage1/`：Stage-1 实验用过的云端脚本存档（带清单与哈希），不属于使用说明。

## License and attribution / 许可与归属

This fork is based on [Physical Intelligence's openpi](https://github.com/Physical-Intelligence/openpi). The existing [Apache License 2.0](LICENSE), [LICENSE_GEMMA.txt](LICENSE_GEMMA.txt), and upstream notices are retained unchanged. Copyright © 2026 Hangzhou HeymanDex Technology Co., Ltd. applies only to company-owned modifications; no third-party ownership is claimed and no proprietary restriction is added to Apache-licensed code.

Modified for HeymanDex / BiyiVLA: this README and the upstream files carrying modification notices include the local training, normalization, policy, streaming and project-configuration integrations. These notices identify changes under Apache-2.0 §4(b); they do not replace upstream attribution. The shared `src/openpi/training/source_contract.py` retains all existing valid grants.

No model weights or checkpoints are hosted in this GitHub repository, and this update introduces no new weight license. Code licensing does not determine the terms of separately hosted weights (including Hugging Face releases), datasets, CAD, SDK assets or company trademarks; those are outside this code-license update and retain their own applicable terms.
