# BiyiVLA π0.5 项目与环境安装手册（Ubuntu）

核对日期：2026-11-16。适用项目：`biyivla-pi05-openpi` 当前工作区。

本文依据本项目的 `pyproject.toml`、`uv.lock`、Stage-1 启动脚本、推理入口和真机客户端编写，不是直接套用上游 OpenPI 安装说明。文中的命令供部署人员执行；编写本手册时未重新安装环境、下载模型、启动训练或连接机器人。

## 1. 项目说明与阅读顺序

本项目在 OpenPI 上增加了 BiyiVLA 的 π0.5 数据适配、Stage-1 PyTorch 全参数微调、标准/RTC 推理和 RM65＋SG100 真机执行入口。

| 用途 | 主要入口 | 需要机器人吗 |
| --- | --- | --- |
| 标准模型推理服务 | `scripts/biyi/infer_pi05.py` | 不需要 |
| RTC 模型推理服务 | `scripts/biyi/infer_pi05_rtc.py` | 不需要 |
| Stage-1 微调 | `scripts/biyi/train_pi05_stage1.sh` | 不需要，使用离线数据集 |
| RM65＋SG100 执行 | `scripts/biyi_real/run_pi05_real.py` | 需要机械臂、灵巧手和两台相机 |

对外接口是 `state[17]` 和 `actions[50,17]`：前 6 维为 RM65，后 11 维为 SG100；模型内部保持 32 维、50 步 action chunk。输入使用 head 和 wrist 两路 RGB，缺失的第三路视角由适配器补零并屏蔽。

推荐阅读路线：

- 仅部署推理：完成第 2～8 节。
- 需要训练：再完成第 9 节。
- 需要真机：先完成无机器人推理验收，再阅读第 10 节；不要用真机启动命令测试安装是否成功。
- 排查问题：参见第 11 节，最终验收见第 12 节。

模型环境和真机环境必须分开。模型环境安装 Torch/JAX；真机环境使用 AVP-SG100、相机和机器人 SDK，只补充轻量通信依赖。本项目的模型侧流程不要求安装 ROS，也不要求 Apple Vision Pro 在线。

## 2. 系统、硬件与版本基线

### 2.1 系统与资源

以 Ubuntu 22.04 LTS、x86_64 为基线：项目根 README 明确记录测试过 Ubuntu 22.04。Ubuntu 24.04、ARM/Jetson 等不能直接视为已验证组合，需要另做轮子、驱动和 SDK 兼容性验证。

| 场景 | 资源规划与限制 |
| --- | --- |
| 模型推理 | NVIDIA GPU。上游 README 给出显存大于 8 GB 的估计；本项目标准/RTC 的实际需求需按 checkpoint、图像、采样步数测试，不能将 8 GB 当成保证值 |
| Stage-1 全参数微调 | 上游全量微调估计大于 70 GB 显存；当前正式启动器使用两张 GPU 的 DDP，现有准备文档以 2×H20 为目标，必须先做显存 smoke |
| 仅真机客户端 | 不要求本机有推理 GPU，可通过网络连接模型服务器 |
| 存储 | 环境、缓存、模型、数据集和 checkpoint 放到容量足够的 SSD；训练空间按实际数据量与保存次数估算，不要依赖小容量系统盘 |

DDP 在每张卡上复制模型和优化器状态，不会简单把两张卡显存合并。两张小显存 GPU 不等于一张大显存 GPU。Stage-1 是全参数微调，不是 LoRA；不要用上游 LoRA 的显存估计替代它。

现有 Stage-1 文档建议按每份完整模型/优化器 checkpoint 约 22 GB 进行初步预算，实际以第一次保存结果为准。当前 PyTorch trainer 不会因设置 `keep_period` 就自动轮转清理 checkpoint。

### 2.2 模型环境版本

以仓库锁文件为准，不要自行升级到最新 Torch、JAX、Transformers 或 LeRobot。

| 项目 | 当前基线 | 依据 |
| --- | --- | --- |
| Python | 3.11 | `.python-version`；项目要求至少 3.11 |
| PyTorch | 2.7.1 | `pyproject.toml`、`uv.lock` |
| TorchVision | 0.22.1 | `uv.lock` |
| CUDA runtime | x86 Linux 锁定依赖为 12.6 系列 | `uv.lock` 中 Torch 的 NVIDIA 依赖 |
| JAX / jaxlib | 0.5.3，项目包含 CUDA 12 extra | `pyproject.toml`、`uv.lock` |
| Transformers | 4.53.2，另需仓库补丁 | `pyproject.toml`、`transformers_replace/` |
| NumPy | 1.26.4 | `uv.lock`，项目约束 `<2.0` |
| Hugging Face Hub | 0.32.3 | `uv.lock` |
| LeRobot | Git commit `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` | `tool.uv.sources`、`uv.lock` |

`nvidia-smi` 显示的 CUDA 版本不是当前 Python 环境使用的 runtime 版本；后者查看 `torch.version.cuda`。例如主机显示 CUDA 13.x，并不要求将本项目改为 CUDA 13。PyTorch 官方也提供 2.7.1 的 CUDA 12.6 构建，参见[官方历史版本说明](https://pytorch.org/get-started/previous-versions/#v271)。

## 3. Ubuntu 系统准备

### 3.1 安装基础工具和动态库

以下命令只安装系统依赖，不安装 Python 项目包：

```bash
sudo apt update
sudo apt install -y \
  git git-lfs curl ca-certificates \
  build-essential cmake pkg-config \
  ffmpeg libgl1 libglib2.0-0 libegl1 libglfw3 \
  libusb-1.0-0-dev libudev-dev \
  unzip rsync tmux
git lfs install
```

FFmpeg 用于数据集视频读取；OpenCV/可视化相关库也需要系统动态库。锁文件包含 TorchCodec，单纯 `import torch` 成功并不能证明视频解码可用。[TorchCodec 0.4.0 文档](https://github.com/meta-pytorch/torchcodec/tree/v0.4.0#installing-torchcodec)说明其解码依赖 FFmpeg，支持 FFmpeg 4～7。

### 3.2 检查 NVIDIA 驱动

```bash
uname -m
lsb_release -ds
nvidia-smi
nvidia-smi -L
```

预期架构为 `x86_64`，GPU 能正常列出。云服务器已有可用驱动时跳过驱动安装，不要覆盖云镜像提供的驱动。

全新 Ubuntu 且驱动不可用时，可按 [Ubuntu 官方驱动安装说明](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/)选择适配显卡的驱动。普通工作站示例：

```bash
sudo apt install -y ubuntu-drivers-common
ubuntu-drivers list
sudo ubuntu-drivers install
```

安装后安排重启；Secure Boot 机器按系统提示完成模块签名/MOK 处理。重启会中断会话和任务，应在没有运行中任务时执行。服务器计算驱动的选择以官方 `--gpgpu` 流程和硬件要求为准。

驱动必须支持锁定的 CUDA 软件栈，并通过后文 GPU 运算检查。本手册不要求先安装完整 CUDA Toolkit，也不要求 `nvcc` 必须存在；不要为了让 `nvcc --version` 有输出而混装多套 CUDA/cuDNN。

## 4. 获取本项目并规划路径

### 4.1 路径约定

下面使用普通用户可写路径。空间不足时，先将 `BIYI_ROOT` 改为已确认的 SSD 数据盘目录；若希望环境本身也在数据盘，将 `BIYI_PROJECT_DIR` 一并放到数据盘。

```bash
export BIYI_PROJECT_DIR="$HOME/projects/biyivla-pi05-openpi"
export BIYI_ROOT="$HOME/biyivla-work"
mkdir -p "$(dirname "$BIYI_PROJECT_DIR")"
mkdir -p "$BIYI_ROOT"/{models,datasets,assets,checkpoints,cache,tmp,logs,envs}
df -h "$BIYI_ROOT"
```

这些环境变量只对当前 shell 及其子进程生效。新终端中需要重新设置。建议将不含凭据的路径配置保存在个人部署配置中，不要把真实 token 写入脚本或提交到 Git。

### 4.2 克隆 BiyiVLA 分支，而不是上游 OpenPI

以下仓库地址来自现有 Stage-1 部署文档；私有仓库需要预先配置访问权限。若团队迁移了仓库，使用团队提供的实际地址。

```bash
git clone --recurse-submodules \
  https://github.com/YSJHYX/biyivla-pi05-openpi.git \
  "$BIYI_PROJECT_DIR"
cd "$BIYI_PROJECT_DIR"
git submodule update --init --recursive
git rev-parse HEAD
git status --short
```

已有项目时不要再次 clone 到同一路径。进入现有目录核对分支和改动即可，不要执行 `git reset --hard` 或覆盖本地修改。

正式复现应在新克隆、无本地改动的副本中检出团队归档的完整 commit，再初始化子模块。当前工作区若存在尚未提交的训练/推理修改，单纯复制 HEAD 编号不能复现它们，需先由维护者归档对应版本。本手册不要求推送或丢弃这些改动。

### 4.3 关键目录

```text
biyivla-pi05-openpi/
├── pyproject.toml / uv.lock       模型依赖与锁定版本
├── src/openpi/                   模型、适配器、训练和服务实现
├── packages/openpi-client/       WebSocket 通信客户端
├── scripts/biyi/                 Stage-1、标准与 RTC 推理入口
├── scripts/biyi_real/            真机调度与 checkpoint 手部后端
└── docs/                        通用说明及本安装手册
```

模型权重、私有数据集、AVP-SG100 和 SG100 厂商 SDK 不是执行 `uv sync` 后自动获得的资源。

## 5. 安装模型环境

### 5.1 安装 uv

采用 [uv 官方安装器](https://docs.astral.sh/uv/getting-started/installation/)。执行下载脚本前可先查看其内容；已有 uv 时只需检查版本。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

本手册不要求 Conda。若当前已激活其他 Conda/venv，建议先退出，再按下文使用明确的解释器路径，避免出现“激活 pi05，但实际上调用另一个 OpenPI 环境”的情况。

### 5.2 配置缓存与 Python 3.11

```bash
cd "$BIYI_PROJECT_DIR"
export HF_HOME="$BIYI_ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$BIYI_ROOT/cache/torch"
export XDG_CACHE_HOME="$BIYI_ROOT/cache"
export OPENPI_DATA_HOME="$BIYI_ROOT/cache/openpi"
export UV_CACHE_DIR="$BIYI_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$BIYI_ROOT/envs/python"
export UV_PROJECT_ENVIRONMENT="$BIYI_PROJECT_DIR/.venv"
export UV_LINK_MODE=copy
export TMPDIR="$BIYI_ROOT/tmp"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TORCH_HOME" \
  "$OPENPI_DATA_HOME" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$TMPDIR"
uv python install 3.11
```

显式使用 `UV_LINK_MODE=copy`，让后续 Transformers 补丁修改本环境中的独立副本，不经硬链接污染共享缓存。含义见 [uv link-mode 设置](https://docs.astral.sh/uv/reference/settings/#link-mode)。

### 5.3 按锁文件安装

以下 `uv venv` 命令用于新建环境。已有 `.venv` 时先确认它属于本项目、Python 为 3.11，不要无备份重建正在使用的环境。

```bash
uv venv --python 3.11 "$UV_PROJECT_ENVIRONMENT"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --group dev
export BIYI_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
export BIYI_TORCHRUN="$UV_PROJECT_ENVIRONMENT/bin/torchrun"
"$BIYI_PYTHON" --version
"$BIYI_PYTHON" -c 'import openpi, openpi_client; print(openpi.__file__); print(openpi_client.__file__)'
```

`GIT_LFS_SKIP_SMUDGE=1` 沿用仓库对 LeRobot Git 依赖的安装要求，不会下载训练数据。`--frozen` 使用已有锁文件而不重新解析版本；注意它也不会检查锁文件是否与项目元数据一致，因此源码和锁文件必须来自同一归档版本。[uv 同步说明](https://docs.astral.sh/uv/concepts/projects/sync/)还说明，项目及 workspace 成员默认以 editable 方式安装，本项目不需要再通过一次无约束的 `pip install -e .` 重解析依赖。

模型环境不要另装最新版 `lerobot`、`torch`、`transformers`；不要默认安装 `--all-groups`。BiyiVLA 的 LeRobot 路径不需要可选的 `rlds`/TensorFlow 组。

### 5.4 安装 Transformers 必需补丁

仅安装 Transformers 4.53.2 不够。仓库补丁涉及 Gemma/PaliGemma/SigLIP 的 AdaRMS、精度和 KV-cache 行为。以下命令只应作用于上一步建立的独立模型环境，不要指向系统或其他项目的 Transformers 目录。

```bash
cd "$BIYI_PROJECT_DIR"
BIYI_TRANSFORMERS_DIR="$("$BIYI_PYTHON" -c \
  'from pathlib import Path; import transformers; print(Path(transformers.__file__).parent)')"
"$BIYI_PYTHON" -c 'import transformers; assert transformers.__version__ == "4.53.2"'
printf '%s\n' "$BIYI_TRANSFORMERS_DIR"
cp -R src/openpi/models_pytorch/transformers_replace/. "$BIYI_TRANSFORMERS_DIR/"
```

逐文件核对补丁，而不只判断版本号：

```bash
for BIYI_PATCH_FILE in \
  models/gemma/configuration_gemma.py \
  models/gemma/modeling_gemma.py \
  models/paligemma/modeling_paligemma.py \
  models/siglip/modeling_siglip.py \
  models/siglip/check.py; do
  cmp "src/openpi/models_pytorch/transformers_replace/$BIYI_PATCH_FILE" \
      "$BIYI_TRANSFORMERS_DIR/$BIYI_PATCH_FILE" || exit 1
done
"$BIYI_PYTHON" - <<'PY'
import transformers
from transformers.models.siglip import check
assert transformers.__version__ == "4.53.2"
assert check.check_whether_transformers_replace_is_installed_correctly()
print("TRANSFORMERS_PATCH = PASS")
PY
```

当前 `check.py` 的检查函数实际上只返回版本是否等于 4.53.2，不能单独证明四个模型文件已经替换，因此必须保留前面的 `cmp` 检查。

若已有环境曾用 hardlink 安装包，仅设置 `UV_LINK_MODE=copy` 不会自动断开原有硬链接。先在已停止模型任务的独立环境中按 copy 模式重装该包，再应用补丁：

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen --group dev \
  --link-mode copy --reinstall-package transformers
```

重装/更新 Transformers 后都要重新执行补丁复制和校验。

## 6. 模型环境验收

以下检查不连接机器人，也不下载完整模型。

### 6.1 版本与 GPU 运算

```bash
"$BIYI_PYTHON" - <<'PY'
import importlib.metadata as metadata
import sys
import torch

assert sys.version_info[:2] == (3, 11)
for name in ("torch", "torchvision", "transformers", "numpy", "jax", "jaxlib", "huggingface-hub"):
    print(name, metadata.version(name))
assert torch.__version__.split("+")[0] == "2.7.1"
assert metadata.version("transformers") == "4.53.2"
assert metadata.version("numpy") == "1.26.4"
assert metadata.version("jax") == "0.5.3"
print("Python:", sys.executable)
print("Torch CUDA runtime:", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA 不可用，先检查驱动与解释器"
print("GPU count:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index))
assert torch.cuda.is_bf16_supported(), "本流程要求 BF16，需检查 GPU/运行时"
x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all()
print("MODEL_ENV_GPU = PASS")
PY
```

两卡训练还需检查 `nvidia-smi topo -m` 和两个 GPU 是否可见。单次矩阵运算不代表完整模型、优化器分配和保存/恢复一定能成功，后续必须做训练 smoke。

本手册后续为 PyTorch 流程，可将辅助 JAX 运算放到 CPU，避免其与 Torch 竞争 GPU 显存：

```bash
export JAX_PLATFORMS=cpu
```

这不妨碍 Torch 使用 CUDA，也不删除锁定的 JAX 依赖。若另行运行 JAX 训练，应在单独会话撤销此设置并独立验证，不要照搬本 PyTorch 流程。

### 6.2 解码依赖与离线单元测试

```bash
ffmpeg -version
"$BIYI_PYTHON" -c 'import av, cv2; print("PyAV:", av.__version__); print("OpenCV:", cv2.__version__)'
"$BIYI_PYTHON" -c 'from torchcodec.decoders import VideoDecoder; print("TORCHCODEC_IMPORT = PASS")'
JAX_PLATFORMS=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$BIYI_PYTHON" -m pytest -q \
  scripts/biyi_real/runtime_test.py \
  scripts/biyi_real/checkpoint_hand_backend_test.py \
  src/openpi/models_pytorch/rtc_test.py \
  src/openpi/policies/biyivla_rtc_policy_test.py
```

所列测试为离线调度、mock 手部后端和 RTC 数值/维度检查，不会打开真实 SDK 连接。TorchCodec import 成功也不代表某个数据集视频必然可解码；训练前还需通过数据集预检。

## 7. 准备 tokenizer 和模型权重

### 7.1 预缓存 PaliGemma tokenizer

```bash
"$BIYI_PYTHON" - <<'PY'
from openpi.models.tokenizer import PaligemmaTokenizer
PaligemmaTokenizer(200)
print("PALIGEMMA_TOKENIZER = PASS")
PY
```

该步骤会访问公开的 `gs://big_vision/paligemma_tokenizer.model`，缓存到 `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`。即使 checkpoint 已在本地，首次推理仍可能需要这个文件。部署离线机器前应先把 tokenizer 缓存准备好；网络错误不是模型文件损坏的直接证据。

### 7.2 区分三类 checkpoint

| 类型 | 用途 | 必需内容 |
| --- | --- | --- |
| 已转换的 π0.5 PyTorch base | 初始化 Stage-1 | `model.safetensors`，且匹配当前 preflight 的固定大小和 SHA256 |
| BiyiVLA 微调后的 step 目录 | 标准/RTC 推理 | `model.safetensors` 和 `assets/biyi_stage1/norm_stats.json` |
| 可恢复训练的 step 目录 | 继续同一正式训练 | 除模型和 norm assets 外，还需要 `optimizer.pt`、`metadata.pt`，实验目录需要 `wandb_id.txt` |

推理目录最小结构：

```text
YOUR_CHECKPOINT_STEP/
├── model.safetensors
└── assets/
    └── biyi_stage1/
        └── norm_stats.json
```

推理时传入实际 step 目录，不是它上面的 run 目录，也不是 `model.safetensors` 文件路径。不要根据目录名猜测格式；`9747`、`step-9747` 等名称均应按实际导出结果填写。

本仓库不提供私有 BiyiVLA 训练结果的通用下载地址。需从团队授权的模型仓库或已验证副本获取，保留文件校验记录。不要把任意上游 `pi05_base` 当作已适配 BiyiVLA 的执行策略，也不要替换成其他实验的 norm stats。

已有模型在另一台机器上时，可通过 `rsync`/`scp` 同步整个 step 目录；不要只复制权重而漏掉 `assets/`。如果需要 JAX→PyTorch 转换，可参考 [转换脚本](../examples/convert_jax_model_to_pytorch.py)，但转换结果仍必须满足对应用途的检查条件；不保证重新转换的 base 会自动符合 Stage-1 固定哈希。

## 8. 无机器人启动与推理验收

本节只运行模型服务和合成请求，不运行真机客户端。

### 8.1 指定并检查推理 checkpoint

```bash
cd "$BIYI_PROJECT_DIR"
export BIYI_INFER_CHECKPOINT="$BIYI_ROOT/checkpoints/YOUR_RUN/YOUR_STEP"
test -s "$BIYI_INFER_CHECKPOINT/model.safetensors"
test -s "$BIYI_INFER_CHECKPOINT/assets/biyi_stage1/norm_stats.json"
```

先将 `YOUR_RUN/YOUR_STEP` 替换为实际目录；两个 `test` 都应返回 0。只做推理不需要设置 Stage-1 的训练数据路径，也不需要登录 W&B。

### 8.2 标准推理服务

终端 A，在已设置前文变量的模型环境中运行：

```bash
cd "$BIYI_PROJECT_DIR"
JAX_PLATFORMS=cpu "$BIYI_PYTHON" -m scripts.biyi.infer_pi05 \
  --checkpoint-dir "$BIYI_INFER_CHECKPOINT" \
  --device cuda:0 \
  --host 127.0.0.1 \
  --port 8000 \
  --num-steps 10 \
  --seed 0
```

本地联调默认只绑定回环地址。远程部署时才将 host 改为 `0.0.0.0`，并通过受控内网、SSH 转发或防火墙限定访问；不要把当前策略服务当作带完备鉴权的公网服务。

### 8.3 发送合成请求

终端 B 重新设置 `BIYI_PROJECT_DIR`、`BIYI_PYTHON`，然后执行：

```bash
cd "$BIYI_PROJECT_DIR"
timeout 180s "$BIYI_PYTHON" - <<'PY'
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
result = client.infer(observation)
actions = np.asarray(result["actions"])
assert actions.shape == (50, 17), actions.shape
assert np.isfinite(actions).all()
print("WEBSOCKET_INFERENCE = PASS", actions.shape)
PY
```

合成图片和零状态只用于验证接口，不评价任务效果，也绝不能把这段测试输出直接送给机器人。首次加载可能比后续推理慢；超时后先检查服务端日志和显存，不要盲目启动更多实例。

### 8.4 RTC 服务（可选）

先停止标准服务，避免争用同一个端口或重复占用显存，再启动：

```bash
JAX_PLATFORMS=cpu "$BIYI_PYTHON" -m scripts.biyi.infer_pi05_rtc \
  --checkpoint-dir "$BIYI_INFER_CHECKPOINT" \
  --device cuda:0 \
  --host 127.0.0.1 \
  --port 8000 \
  --num-steps 10 \
  --prefix-attention-schedule exp \
  --max-guidance-weight 5.0 \
  --seed 0
```

第一帧可以复用标准 observation，metadata 应显示 `rtc=true`。后续 RTC 请求的 `action_prefix`、延迟预测和实际执行 tick 对齐方式见 [推理说明](../scripts/biyi/README_inference.md)。RTC 属于推理时引导，不要求为启用它重新训练，但也不是安全控制器。

## 9. Stage-1 训练环境与启动（可选）

### 9.1 准备已验证 base

将团队已验证的 base 放在下述目录，不要将 `BIYI_BASE_CHECKPOINT_DIR` 指向单个文件：

```bash
export BIYI_BASE_CHECKPOINT_DIR="$BIYI_ROOT/models/pi05_base_pytorch"
stat -c '%s bytes' "$BIYI_BASE_CHECKPOINT_DIR/model.safetensors"
sha256sum "$BIYI_BASE_CHECKPOINT_DIR/model.safetensors"
```

当前 `preflight_pi05_stage1.py` 要求：

```text
size   = 7233650408 bytes
SHA256 = dbcbe3ea978ce1d6f791582fa034e7ece8a41feaad2d3c9a5b014c1938610e2a
```

不一致应停止排查来源或传输完整性，不要修改校验常量绕过检查。安装成功不等于已具备这个特定 base。

### 9.2 登录与权限检查

正式训练会检查 Hugging Face 身份/数据集权限和在线 W&B 权限。只有本地推理时无需完成 W&B 这一步。

当前锁文件的 Hub 为 0.32.3，使用该版本已有的 `huggingface-cli`，不要为了获得新版 `hf` 命令而升级依赖。命令依据 [Hub 0.32.3 官方 CLI 文档](https://huggingface.co/docs/huggingface_hub/v0.32.3/guides/cli)。

```bash
"$UV_PROJECT_ENVIRONMENT/bin/huggingface-cli" login
"$UV_PROJECT_ENVIRONMENT/bin/huggingface-cli" whoami
"$UV_PROJECT_ENVIRONMENT/bin/wandb" login
export BIYI_DATASET_REPO_ID='YOUR_ORG/YOUR_FROZEN_DATASET'
bash scripts/biyi/train_pi05_stage1.sh auth-check
```

在交互提示中提供凭据；不需要写 Git 凭据时拒绝保存为 Git credential。也可以通过团队的 secret 管理注入 `HF_TOKEN`、`WANDB_API_KEY`，但不要将 token 放进 Git、README、命令参数或共享 shell 历史。正式训练不能使用 `WANDB_MODE=offline/disabled` 代替在线认证。

### 9.3 下载完整、冻结版本的数据集

数据集必须符合当前 LeRobot v2.1 路径：

- `observation.state`、`action` 均为有限的 `float32[17]`。
- 包含 `observation.images.head` 和 `observation.images.wrist`。
- 有 `meta/info.json`、`meta/episodes.jsonl`、`meta/tasks.jsonl`、完整 Parquet 和视频文件。
- task 中包含采集时的实际任务指令；确认 state/action 单位、坐标系和部署 checkpoint 一致。

Hugging Face 同步示例，revision 必须替换为团队冻结的数据集 commit，而不是随时变化的 `main`：

```bash
export BIYI_DATASET_LOCAL_ROOT="$BIYI_ROOT/datasets/biyivla-frozen"
export BIYI_DATASET_REVISION='REPLACE_WITH_FROZEN_DATASET_COMMIT'
"$BIYI_PYTHON" - <<'PY'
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

该写法使用 [Hub 0.32.3 的 snapshot_download](https://huggingface.co/docs/huggingface_hub/v0.32.3/guides/download)；会写入指定本地目录，首次使用应选择新的数据集目录，不要与另一 revision 的旧文件混用。不要只下载 meta 或只有 Git LFS 指针的文件。

如果一个快照混合 train/validation，设置 `BIYI_TRAIN_EPISODES` 为完整、冻结的原始训练 episode ID 列表，使用逗号分隔。只有 `info.json` 的 train split 覆盖全部 episode 时才可省略；不要将 validation 用于计算归一化统计。

### 9.4 设置训练路径并计算统计

```bash
export BIYI_ASSETS_BASE_DIR="$BIYI_ROOT/assets/stage1"
export BIYI_CHECKPOINT_BASE_DIR="$BIYI_ROOT/checkpoints/stage1"
export BIYI_PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
export BIYI_TORCHRUN="$UV_PROJECT_ENVIRONMENT/bin/torchrun"
mkdir -p "$BIYI_ASSETS_BASE_DIR" "$BIYI_CHECKPOINT_BASE_DIR"
bash scripts/biyi/train_pi05_stage1.sh compute-stats
```

成功后应生成：

```text
<BIYI_ASSETS_BASE_DIR>/pi05_biyi_stage1/biyi_stage1/
├── norm_stats.json
└── stage1_train_stats_manifest.json
```

统计基于选定 train split，包含最后不足一个 batch 的数据；manifest 记录数据集 ID、本地路径、训练 IDs、帧数和元数据/统计哈希。迁移数据路径或更换 split 后应重新核对并计算，不要复用 Task 3B、18 维或其他任务的旧 stats。

### 9.5 先做 smoke，再正式训练

单 GPU 最小 smoke 示例：

```bash
BIYI_EXP_NAME=local_smoke_install_001 BIYI_BATCH_SIZE=1 \
  bash scripts/biyi/train_pi05_stage1.sh local-smoke
```

它是真实的全参数训练/优化器/保存检查，不是轻量 import 测试；显存不足时可能 OOM。每次使用新的实验名，不覆盖已有目录。

有两张合适 GPU 时，从保守全局 batch 开始做 DDP 显存与恢复测试：

```bash
BIYI_EXP_NAME=h20_memory_smoke_bs8_001 BIYI_BATCH_SIZE=8 \
  bash scripts/biyi/train_pi05_stage1.sh h20-smoke
```

默认总计 30 步：先训练到 20 步，保存后恢复到 30 步。检查第一步 AdamW 状态分配、两卡显存、稳定 step time、磁盘空间和 checkpoint 恢复。smoke 的 W&B 明确关闭；不能由此证明正式在线认证已通过。

当前启动器与配置的关键行为：

| 项目 | 当前行为 |
| --- | --- |
| 正式 `train` / `h20-smoke` | 固定 `torchrun --nproc_per_node=2`，不是自动按 GPU 数量选择 |
| `BIYI_BATCH_SIZE` | 全局 batch，两卡时必须为正偶数；没有梯度累积 |
| 正式训练 | 显式设置 `BIYI_EXP_NAME`、`BIYI_NUM_TRAIN_STEPS`；W&B 开启，project 为 `BiyiVLA-Stage1` |
| 正式默认保存间隔 | 当前脚本/配置为 4000，不是旧说明中的 1000；也保存实际最后一步 |
| 当前 15256 步配方 | warmup 特例为 1525，要求保存间隔 4000 |
| 续训 | 同一 run、同一 schedule，且要求 `wandb_id.txt`；不能拿 smoke 目录当正式 run |

通过数据冻结、认证、stats、显存与保存/恢复检查后，以下用 10000 步作示例；实际 batch/步数由数据量和 smoke 结果决定：

```bash
export BIYI_EXP_NAME=pi05_biyi_stage1_install_example
export BIYI_NUM_TRAIN_STEPS=10000
bash scripts/biyi/train_pi05_stage1.sh preflight
BIYI_BATCH_SIZE=32 BIYI_SAVE_INTERVAL=4000 \
  bash scripts/biyi/train_pi05_stage1.sh train
```

应看到 `TRAINING_RECIPE_GATE = PASS`、HF/W&B 认证通过及数据/stats/base 通过。不要仅因训练 loss 下降就认定可安全部署真机。

续训时恢复原来所有数据、模型、目录、步数和 batch 设置，再执行：

```bash
BIYI_RESUME=1 BIYI_BATCH_SIZE=32 BIYI_SAVE_INTERVAL=4000 \
  bash scripts/biyi/train_pi05_stage1.sh train
```

当前 Stage-1 优化器分组与更早的单组/旧两组状态不兼容；旧 `optimizer.pt` 不应直接续训到当前实现。详细约束见 [Stage-1 说明](../scripts/biyi/README_stage1.md)，有差异时以归档版本的启动器和预检为准。

## 10. RM65＋SG100 真机环境（可选）

### 10.1 范围与安全前提

本项目的真机客户端依赖独立的 `AVP-SG100` 和厂商 SDK；主项目的 `uv.lock` 没有锁定这套硬件依赖，不能将模型环境安装成功视为硬件已安装/已验证。

必须先具备：

- 适配当前硬件的 AVP-SG100 副本及已验证的机器人环境，现有工作站使用 Python 3.10 的 `avp_sg100`。
- RealSense D455/head、D405/wrist，USB 3 连接、实际序列号和工作 profile。
- RealMan API2 的 `Robotic_Arm` Python 包及原生库，机器人 IP/端口与固件匹配。
- `SG100_SDK_Publish` 的头文件、Linux x86_64 动态库和 `joint_angle_map_v3.0.json`；SDK 版本、右手映射与硬件标定一致。
- 串口权限、空旷工作区、有人值守的物理急停；没有其他 teleop/推理进程同时控制机械臂和手。

全新 Ubuntu 上，应先按 AVP-SG100 和供应商说明建立硬件环境，并记录已验证版本/保留 wheel。RealSense 官方包名为 `pyrealsense2`，参见[官方 Python 安装说明](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/readme.md)；RealMan 包名为 `Robotic_Arm`，参见 [API2 官方仓库](https://github.com/RealManRobot/RM_API2)。AVP-SG100 的 editable 安装本身不会自动安装这两个额外 SDK，也不包括 SG100 厂商发布包。不要在已验证环境里无约束升级这些 SDK。

不需要把完整 OpenPI/Torch/JAX 装到机器人环境。若只有服务器侧训练/推理需求，跳过本节全部硬件操作。

### 10.2 在已有硬件环境中补充本项目客户端依赖

先将下列路径改成实际位置；`BIYI_ROBOT_PYTHON` 必须指向已验证的机器人解释器，不是模型 `.venv`：

```bash
export BIYI_AVP_ROOT="$HOME/AVP-SG100"
export SG100_SDK_DIR="$HOME/SG100_SDK_Publish"
export BIYI_ROBOT_PYTHON="$HOME/miniconda3/envs/avp_sg100/bin/python"
cd "$BIYI_PROJECT_DIR"
"$BIYI_ROBOT_PYTHON" -m pip install -r scripts/biyi_real/requirements.txt
"$BIYI_ROBOT_PYTHON" - <<'PY'
import numpy
import PIL
import msgpack
import websockets.sync.client
import pyrealsense2
from Robotic_Arm.rm_robot_interface import RoboticArm
print("ROBOT_ENV_IMPORTS = PASS")
PY
test -f "$SG100_SDK_DIR/include/sg100_device.h"
test -f "$SG100_SDK_DIR/lib/linux-x86_64/libsg100_sdk.so"
test -f "$SG100_SDK_DIR/joint_angle_map_v3.0.json"
```

此处只做导入和文件存在检查，不实例化机器人/串口连接。客户端运行时会将本项目的 `packages/openpi-client/src` 与 `--avp-root` 加入路径，通常无需手工拼接旧工作站的 `PYTHONPATH`。SG100 C++ wrapper 需要系统 `g++`，首次构建还要求 AVP-SG100 相应目录可写。

串口权限不足时使用用户组授权，而不是把设备改成全员可写：

```bash
sudo usermod -aG dialout "$USER"
```

注销并重新登录后生效。使用 `ls -l /dev/serial/by-id/` 识别实际 SG100 设备，可将稳定的 by-id 路径传给 `--hand-port`。RealSense 的 udev 规则按供应商步骤安装，不能以长期 `sudo` 运行客户端替代权限配置。

### 10.3 真机启动前必须知道的当前实现

**下面的启动命令会连接真实硬件，并且在等待 Enter 前就会执行启动位姿运动。Enter 只控制后续策略流使能，不是所有运动的总开关。**

当前代码的启动位姿为手部 `thumb_j2=-31°`、其余为 0，RM65 J1～J6 为 `[2.867, -105.170, 123.329, -10.844, -95.298, -73.636]°`，启动 `rm_movej` 速度参数为 25%。这只是代码中的预设，不是对新场地/新设备安全性的保证。

还需确认以下边界：

- 真机客户端的 `CheckpointSG100Backend` 当前把全部 11 个关节放入 active 集合，不能假设它继承 teleop 的单轴验证 allowlist。
- 手部输出按当前客户端约定解释为 checkpoint 的 `SDK_user_rad`，不再额外应用 canonical `F_cmd`；训练数据、checkpoint 与现场标定必须匹配。
- RM65 state 使用真实反馈，SG100 state 使用最近已发送目标的 command proxy，不是已经验证的手部实测反馈闭环；不要将两者混淆。
- `OUTPUT_LIMIT` 来自 AVP-SG100 的当前驱动配置。本机核对时为 `1.5`，不是已确认的 `1.5 A`。环境安装不验证接触力、堵转保护或固件限流效果。

硬件团队确认上述条件之前，不执行下一小节。

### 10.4 经过现场批准后的启动示例

终端 A 使用第 8 节的标准或 RTC 服务。终端 B 设置实际相机序列号、网络与串口，然后运行：

```bash
export BIYI_HEAD_SERIAL='REPLACE_WITH_D455_SERIAL'
export BIYI_WRIST_SERIAL='REPLACE_WITH_D405_SERIAL'
export BIYI_ARM_IP='192.168.1.18'
export BIYI_HAND_PORT='/dev/ttyUSB0'
export BIYI_TASK_PROMPT='REPLACE_WITH_VALIDATED_TASK_PROMPT'
cd "$BIYI_PROJECT_DIR"
"$BIYI_ROBOT_PYTHON" -m scripts.biyi_real.run_pi05_real \
  --avp-root "$BIYI_AVP_ROOT" \
  --hand-sdk-dir "$SG100_SDK_DIR" \
  --server-host 127.0.0.1 \
  --server-port 8000 \
  --arm-ip "$BIYI_ARM_IP" \
  --arm-port 8080 \
  --hand-port "$BIYI_HAND_PORT" \
  --hand-baudrate 1000000 \
  --head-serial "$BIYI_HEAD_SERIAL" \
  --wrist-serial "$BIYI_WRIST_SERIAL" \
  --prompt "$BIYI_TASK_PROMPT"
```

如果模型服务在另一台机器，将 `--server-host` 改为服务器的受控地址。客户端以 30 Hz 消费动作，RM65 后端维持自己的 100 Hz sender；默认执行新块 8 行后异步请求下一块，并按真实经过的 tick 对齐响应。标准/RTC 通过 metadata 自动区分，客户端命令无需切换。

正常退出使用 Ctrl-C，由现有 disable/stop/disconnect 流程清理；不能把软件退出当作物理急停的替代。真机细节见 [客户端说明](../scripts/biyi_real/README.md)及所部署 AVP-SG100 的权威运行手册。

## 11. 常见问题

| 现象 | 优先检查 |
| --- | --- |
| `uv: command not found` | 当前终端是否包含 `$HOME/.local/bin`；重新加载 shell 或显式设置 PATH |
| Python 为 3.10/3.12，或包装在另一个环境 | 检查 `BIYI_PYTHON`、`UV_PROJECT_ENVIRONMENT`；模型侧固定 Python 3.11，不混用机器人解释器 |
| 找不到 `openpi` / `openpi_client` | 是否在正确仓库按 `uv sync --frozen` 安装；不要调用另一份 `/home/.../openpi/.venv/bin/python` |
| `torch.cuda.is_available()` 为 False | 驱动、GPU 可见性、实际 Python 和 Torch 构建；`nvidia-smi` 正常并不单独保证 Python CUDA 正常 |
| JAX 初始化抢占显存或 CUDA 库版本冲突 | 本 PyTorch 流程先使用 `JAX_PLATFORMS=cpu`；检查外部 Conda/CUDA 的库路径污染，不要无差别重装 CUDA |
| Transformers 报 AdaRMS、cache 等相关错误 | 版本必须为 4.53.2，重新复制并 `cmp` 核对补丁；版本号检查通过不等于补丁完整 |
| TorchCodec/FFmpeg 动态库加载失败 | 检查 FFmpeg 和 Python 包是否使用兼容库；不要仅检查 ffmpeg 可执行文件，也不要盲目升级 Torch/视频包 |
| tokenizer 首次启动失败 | 检查 GCS 网络、`OPENPI_DATA_HOME` 写权限和磁盘；确认公开 tokenizer 已缓存 |
| `hf` 不存在 | 本锁文件使用 Hub 0.32.3，改用环境中的 `huggingface-cli`，不为命令名称升级依赖 |
| `norm_stats` 缺失或形状不是 17D | 推理检查 checkpoint 的 `assets/biyi_stage1/`；训练重新核对数据 split 与 stats manifest |
| base SHA256 不匹配 | 排查是否使用正确 converted base、传输是否完整；不要绕过校验 |
| 正式 preflight 认证失败 | 运行 `auth-check`；检查 HF dataset read 权限、W&B 登录及在线模式，避免在日志里打印 token |
| DDP 找不到第二张卡 | 正式启动器固定两进程；检查 GPU 数量和 `CUDA_VISIBLE_DEVICES`，不存在一个可随意设置的自动单卡开关 |
| smoke 前向正常但 optimizer OOM | 首次 AdamW 状态分配另占显存；下调全局 batch，重新做完整保存/恢复 smoke |
| checkpoint 占满磁盘 | 当前 trainer 无自动轮转；事先规划保存次数并持续看 `df -h`，不要自动删除未备份 checkpoint |
| WebSocket 长时间等待/连接被拒绝 | 先确认服务已就绪、host/port 与防火墙；模型首次加载较慢；不要同时绑定两个 8000 端口服务 |
| SG100 SDK 找不到或映射文件缺失 | 显式传 `--hand-sdk-dir`；检查 headers、平台 `.so`、v3 右手角度表，而不是只复制 Python 文件 |
| 相机/串口被占用 | 关闭其他 viewer、recorder、teleop；同一硬件只能有清晰的唯一 command authority |

JAX 官方也提醒外部 `LD_LIBRARY_PATH` 可能覆盖其 NVIDIA 库，参见 [JAX 安装排错](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)。排查时只调整当前会话中确定冲突的路径，不要删除其他项目所需的系统库配置。

## 12. 安装验收与部署留档

模型推理环境应满足：

- [ ] 已记录代码 commit 和本地修改情况，子模块完整。
- [ ] 使用本项目锁文件与 Python 3.11，核心包版本符合第 2 节。
- [ ] Transformers 补丁逐文件一致，GPU/BF16 运算通过。
- [ ] tokenizer 缓存完成，推理 checkpoint 和自己的 norm stats 完整。
- [ ] 无机器人 WebSocket 请求返回有限的 `(50,17)` 动作。
- [ ] 使用 RTC 时另核对 metadata 与前缀时序，不把首次无前缀请求当作全部 RTC 验收。

训练环境还应满足：

- [ ] base 的大小和 SHA256 匹配；数据集版本、train split 已冻结。
- [ ] train-only stats 和 manifest 校验通过，HF/W&B 认证通过。
- [ ] 两卡训练 smoke 覆盖优化器分配及保存/恢复，并留有显存/磁盘余量。
- [ ] 正式实验名、batch、步数和保存策略已确定，续训使用相同 schedule。

真机部署另行记录机器人/相机/SDK 版本、标定、启动位姿、允许输出与现场安全验收。模型环境安装完成、单元测试通过不等于真机可安全执行。

建议留档：操作系统与驱动版本、`git rev-parse HEAD`、`uv --version`、`sha256sum uv.lock`、Python/包版本、模型与 stats 校验和、数据 revision/训练 IDs，以及部署命令中的非敏感参数。不要收集完整环境变量或 token。

后续代码与锁文件升级时：先停止相关任务、记录原有环境，按新归档版本重新同步依赖，重装/核对 Transformers 补丁，再重复无机器人验收。Docker 为可选部署方式，原有通用说明见 [docs/docker.md](docker.md)；它不能自动补齐本项目私有权重、数据或真机 SDK。

## 13. 维护时应优先核对的项目文件

- [模型依赖声明](../pyproject.toml)与 [uv.lock](../uv.lock)：版本、依赖源和平台条件。
- [训练配置](../src/openpi/training/config.py)：`pi05_biyi_stage1`、模型维度、环境变量和超参数。
- [Stage-1 启动器](../scripts/biyi/train_pi05_stage1.sh)与[预检](../scripts/biyi/preflight_pi05_stage1.py)：真实启动条件、保存间隔、正式训练认证和 base 校验。
- [训练统计脚本](../scripts/biyi/compute_stage1_norm_stats.py)：train-only stats 与 source manifest。
- [标准推理入口](../scripts/biyi/infer_pi05.py)与 [RTC 推理入口](../scripts/biyi/infer_pi05_rtc.py)：准确命令行参数。
- [BiyiVLA 适配器](../src/openpi/policies/biyivla_policy.py)：图像视角与 17→32→17 维度契约。
- [真机入口](../scripts/biyi_real/run_pi05_real.py)与[手部执行后端](../scripts/biyi_real/checkpoint_hand_backend.py)：启动运动、动作域和 command authority。

若其他旧文档与上述同一归档版本的实现矛盾，先核对源码与预检，不要为了让旧命令运行而修改模型维度、跳过检查或降低硬件安全条件。
