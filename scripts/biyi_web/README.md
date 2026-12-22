# BiyiVLA pi05 / g05 本机推理控制台

此页面访问本机 checkpoint、RealSense 和真机 SDK，运行在机器人所在电脑上。
前端为原生 HTML/CSS/JavaScript，无 Node.js 或前端构建步骤。

## 启动

```bash
cd /home/khan/biyivla-pi05-openpi
bash scripts/biyi_web/run.sh
```

浏览器打开 **http://127.0.0.1:7860**。

默认环境：

| 用途 | 配置 |
| --- | --- |
| 网页、RealSense、真机客户端 | `/home/khan/miniconda3/envs/avp_sg100/bin/python` |
| pi05 推理服务 | `/home/khan/openpi/.venv/bin/python` |
| pi05 checkpoint 根目录 | 本仓库的 `checkpoints/` |
| g05 工程 | `/home/khan/TestVLA` |
| g05 推理服务 | `TestVLA/.venv/bin/python`，可通过 `--g05-python` 或 `G05_PYTHON` 指定 |
| g05 checkpoint 根目录 | 优先 `TestVLA/checkpoint`；不存在时识别已有的 `TestVLA/checkpoints` |
| AVP-SG100 | `/home/khan/AVP-SG100` |
| 网页 / WebSocket 端口 | `7860` / `8000` |

启动网页不会自动加载模型、打开相机或连接机器人。需要在页面点击对应按钮。
网页不会覆盖训练或 checkpoint 文件。

## 使用顺序

1. 在“模型配置”中**先选择 pi05 或 g05，再选择该模型目录下的 checkpoint**。
   pi05 检查 `model.safetensors` 和 `assets/biyi_stage1/norm_stats.json`；
   g05 识别 `.pt/.pth`，并检查相应 run 的 `.hydra/config.yaml` 与 `dataset_stats.json`。
   页面显示实际目录、格式与任务兼容性；不同模型的列表、最近选择和结果不会混用。
2. 选择“标准推理”或“RTC 推理”，设置设备和采样步数，点击“加载并启动模型”。
   pi05 分别调用原有 `scripts.biyi.infer_pi05` 或 `scripts.biyi.infer_pi05_rtc`。
   g05 使用本仓库 `scripts.biyi_web.serve_g05` 适配 TestVLA 的原有模型加载、MEM
   历史、processor 和物理动作后处理。等待模型就绪。切换模型、checkpoint 或模式前
   需先退出真机客户端并停止模型服务。
3. 检测相机，选择 D455 / D405 序列号，点击“连接相机”。两个窗口显示真实 RGB
   流、实际采集 FPS 和帧龄；过期图像不会继续标成 LIVE。支持单路全屏。
4. 填写任务指令、RM65 IP/端口和 SG100 串口。点击“连接并进入初始位姿”：
   **这一步会按原脚本移动机器人至初始位姿**，随后完成 anchor 并请求首块动作。
   任务指令必须实际输入，输入框中的灰色示例不算已填写。按钮置灰时，上方会明确
   显示未满足的条件（模型未就绪、相机未连接/超时、指令未填写或单次推理未完成）。
5. 出现“设备已准备完成”后，点击“开始执行”。此按钮相当于原终端中的 Enter，
   触发原有 A-enable 顺序。执行频率为 30 Hz，动作块长度采用当前 checkpoint 的真实配置
   （pi05 为 50，当前 g05 任务为 32），不会把 g05 动作重复填充为 50 步。
6. 点击“停止执行”：向真机客户端的进程组发送 SIGINT，相当于在其终端按下
   Ctrl-C，沿用客户端的设备释放流程。此按钮在连接准备、等待开始和执行期间均可用，
   普通停止不生成关节角快照；相机预览和模型服务继续保留。
7. 点击红色“紧急停止”：先执行 MuJoCo `d` 对应的手部禁用、机械臂禁用与
   `stop_smooth()`，再将 D 边界的关节角快照写入 JSON 并刷盘，最后在真机
   客户端触发 SIGINT（Ctrl-C），沿用原来的设备释放流程。页面随后可下载 JSON。
   等待退出后再断开相机或停止模型。该操作沿用 `d` 的平滑停止语义，不替代硬件急停。

模型、相机和真机异常会显示在页面及运行日志中。若真机在 30 秒内未退出，
控制台会保留相机和模型，显示退出日志，不强制杀死尚在清理 SDK 的客户端。
浏览器关闭或刷新不会停止正在运行的真机客户端；需点击“停止执行”或“紧急停止”。后端终端
直接 Ctrl-C 是原有退出流程，不会生成 D 时刻快照。

首次请求可能进行 PyTorch 编译与 AUTOTUNE，模型服务显示“就绪”后仍需等待首块动作。
推理在独立的单工作线程中串行运行，WebSocket 心跳和健康检查在此期间继续响应。
若更新前出现 `keepalive ping timeout`，需先停止并重新加载模型服务以使用更新后的代码；
只刷新网页不能更新已经运行的 Python 模型进程。`rm_movej -> 1` 则表示机械臂控制器
拒绝初始运动（参数或设备状态错误），属于独立的设备问题，不会自动重试运动。

## 两种模型的推理区别

| 项目 | pi05 | g05 |
| --- | --- | --- |
| 模型动作空间 | 32D | 27D，保留 TestVLA 的 6+6+5 适配器 |
| 真机动作 | 17D 绝对弧度 | 17D 绝对弧度，按 arm / hand_thumb_index / hand_middle_ring 拼接 |
| 动作块 | 50 步 | 从 checkpoint `data.action_size` 读取，当前任务为 32 步 |
| 图像输入 | 客户端补边缩放为 224×224 | 原始 640×480 RGB，使用 g05 自己的图像处理和 MEM 缓存 |
| RTC | pi05 前缀引导与异步对齐 | 按 TestVLA 部署接口的“逐次重算”语义，执行窗口固定为 1；不传 pi05 前缀 |
| SG100 state | 保留现有 checkpoint command proxy | 新鲜有效的 MODE7 SDK-user 回调弧度；反馈缺失或超时则报错 |

g05 的逐次重算与 pi05 前缀引导使用不同机制。选择 g05 时隐藏 pi05 的 guidance weight
和 attention schedule 参数，执行窗口、动作数量、曲线和 JSON 下载自动跟随模型。
普通停止和紧急停止始终针对正在运行的真机客户端，不会因模型选择不一致而被拒绝。
紧急停止已开始时，普通停止不会再次发送 SIGINT 打断禁用与 JSON 保存流程。

g05 需要使用 **RM65SG100Processor** 及本任务的 `arm` / `hand_thumb_index` /
`hand_middle_ring` 统计量。官方 `g05-base` 可以在列表中查看，但其其他机器人统计量
不能直接用于当前 RM65 + SG100。页面会说明不兼容原因，禁止误启动。
运行环境尚未建立时也会明确显示，而不会回退到 pi05 的解释器加载 g05。
g05 环境安装方法见 TestVLA 的 `训练说明.md`。

## 紧急停止关节角 JSON

默认保存在本机 `data/emergency_stops/emergency_<UTC时间>_<唯一ID>.json`，
不会覆盖旧文件。可通过 `--emergency-snapshot-dir /path/to/directory` 更改保存目录。
页面显示实际路径，并提供“下载 JSON”。

主要字段：

| 字段 | 内容 |
| --- | --- |
| `unit` | `rad` |
| `angle_type` | `absolute_joint_position` |
| `arm_joint_angles_rad` | 臂 6 维绝对关节反馈，RM65 关节顺序 |
| `hand_joint_angles_rad` | 手 11 维，禁用前 MODE7 SDK 回调角度，只做度到弧度转换 |
| `state17_rad` | 以上两组按臂 6 + 手 11 拼接 |
| `arm_joint_names` / `hand_joint_names` | 对应的关节名称顺序 |
| `d_pressed_at` / `d_pressed_monotonic_ns` | D 禁用边界的 UTC 时间与本机 monotonic 时间 |
| `feedback` / `sources` | 各设备反馈时间、帧龄、手部模式与有效性标记 |
| `hand_last_command_rad` | 单独留存手部最后指令，明确区别于反馈 |
| `snapshot_complete` / `errors` | 快照完整性与采集/禁用异常 |

为保存“按 D 时”的角度，客户端会先在禁用边界冻结反馈副本，再执行禁用和
文件写入。不会在手部已进入 MODE_NULL 后，使用含义不同的回调覆盖该快照。
SG100 的 MODE7 回调在当前 SDK 中仍保留物理映射验证状态，JSON 明确记录
`canonical_valid` 和 `physical_absolute_mapping_verified`，不会将尚未标定的 SDK
回调宣称为已经验证的 canonical 角度。

反馈缺失、模式不正确、非有限值或过期时会在 `errors` 中记录；无法使用的
关节数据为 `null`，不会用指令值冒充反馈。若磁盘写入失败，会明确报告失败，
并继续 Ctrl-C 退出，以免文件异常阻止停机。重复点击不会中断禁用或写文件。
紧急停止在准备、等待 Enter 与执行阶段均可触发；设备尚未连接时角度可能不可用。

## 仅测试推理

不连接真机也可在模型、相机就绪后展开“执行参数与单次推理”，输入实际需要
测试的 `state17`（6 个 RM65 关节弧度 + 11 个 checkpoint-domain SG100 关节弧度），
点击“运行单次推理”。初始显示的全零数组是测试输入，不是传感器反馈。
页面显示当前模型的 `[H,17]` 动作、延迟、前六关节曲线，并可下载含模型名称的完整 JSON。

单次测试不会发送动作。pi05 RTC 服务接受不带历史前缀的首帧请求；单次测试没有
已执行动作，因此不伪造 RTC 前缀。完整 RTC 前缀引导在真机运行时由原客户端完成。

真机客户端运行期间禁止额外单次测试，避免与真机争用推理服务。
真机的 RM65 状态来自反馈；SG100 按上表采用当前模型要求的状态来源，单位均为 rad。

## 推理效果评估

点击侧栏或页面顶部的“效果评估”，进入 **http://127.0.0.1:7860/evaluation**。
按本次实际执行结果，为以下六项分别选择“是 / 否”；未完成或未执行的步骤选择“否”：

| 评估步骤 | 权重 |
| --- | ---: |
| 机械手是否切换为抓取形态 | 10% |
| 机械手是否到达电机正上方 | 10% |
| 机械手是否成功抓取电机 | 25% |
| 机械手是否把电机抓到治具上方 | 20% |
| 机械手是否成功把电机放入治具 | 25% |
| 机械臂和机械手是否归位并恢复为初始姿态 | 10% |

全部选择后，**加权步骤成功率**为所有选“是”的步骤权重之和。例如仅前四项成功时得分为 65%。
六项全部成功时，整次任务才记为成功。
模型、checkpoint、推理模式和备注可选填写；页面会填入最近加载的模型配置，请核对。

点击“计算并保存 JSON”，后端重新计算结果并保存到本机
`data/evaluations/evaluation_<UTC时间>_<唯一ID>.json`，每次评估独立保存，不覆盖旧文件。
可通过 `--evaluation-dir /path/to/directory` 自定义目录；页面显示完整保存路径并提供下载。
新版文件（`schema_version=2`）包含 `steps`（六项名称、百分比权重 `weight_percent` 与布尔结果）、`success_count`、`total_steps`、
`success_rate`（0–1）、`success_rate_percent`（0–100）、`task_success`、UTC 时间与评估信息。
保存失败时显示错误并保留当前选择；清空选择后可开始下一次评估。
未保存的选择在离开或刷新页面后会清空。使用该页面不需要加载模型或连接硬件。

## 相机共享

后端是两台相机唯一的采集者，使用已有 `RealSenseCamera`，RGB profile 为
640×480 @ 30 FPS，深度关闭，原有曝光/增益保持不变。

- 浏览器通过 MJPEG 查看 JPEG 编码画面。
- 单次推理从同一采集缓存取原始 RGB；pi05 使用原 helper 缩放，g05 使用原始图像。
- 真机脚本新增可选 `--camera-url http://127.0.0.1:7860`，通过本机 HTTP 取无损
  NumPy RGB 和同主机 monotonic 时间戳；不会重复打开 RealSense。
- 原命令不传 `--camera-url` 时仍直接采集相机，原终端操作方式保持可用。

运行时应关闭占用同一相机的独立预览器 / recorder。控制台只管理自己启动的
进程；8000 端口已有服务时会报告占用，不终止外部进程。

## 自定义环境

```bash
bash scripts/biyi_web/run.sh \
  --port 7860 \
  --policy-port 8000 \
  --checkpoint-root /home/khan/biyivla-pi05-openpi/checkpoints \
  --policy-python /home/khan/openpi/.venv/bin/python \
  --robot-python /home/khan/miniconda3/envs/avp_sg100/bin/python \
  --avp-root /home/khan/AVP-SG100
```

指定 g05 的位置和运行环境：

```bash
bash scripts/biyi_web/run.sh \
  --g05-root /home/khan/TestVLA \
  --g05-checkpoint-root /home/khan/TestVLA/checkpoints \
  --g05-python /home/khan/TestVLA/.venv/bin/python
```

`--g05-checkpoint-root` 未指定时自动识别单数/复数目录；指定后严格使用该路径。
`--g05-python` 的解释器需已经安装 TestVLA 的 g05 运行依赖。

网页后端需要 `numpy`、`pillow`、`pyyaml`、`pyrealsense2`、`msgpack` 和支持同步客户端的
`websockets>=11`，现有 `avp_sg100` 已包含这些依赖。若更换后端解释器：

```bash
BIYIVLA_WEB_PYTHON=/path/to/python bash scripts/biyi_web/run.sh
```

默认仅监听 loopback。异机浏览器可通过 SSH 转发本机控制台端口：

```bash
ssh -L 7860:127.0.0.1:7860 khan@<机器人电脑IP>
```

## 验证

前端交互检查（需要 Node.js）：

```bash
node --test scripts/biyi_web/frontend_test.cjs scripts/biyi_web/evaluation_frontend_test.cjs
```

```bash
PYTHONPATH=src:packages/openpi-client/src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /home/khan/miniconda3/envs/avp_sg100/bin/python -m pytest \
  scripts/biyi_web/server_test.py \
  scripts/biyi_web/model_catalog_test.py \
  scripts/biyi_web/websocket_inference_test.py \
  scripts/biyi_real/emergency_stop_test.py \
  scripts/biyi_real/runtime_test.py \
  scripts/biyi_real/checkpoint_hand_backend_test.py -q
```

测试使用模拟相机、临时 WebSocket 服务和模拟子进程，验证共享帧、实际协议、
进程生命周期与原有调度。慢推理测试验证超过心跳超时阈值时连接和健康检查仍正常，
并验证多个连接的模型推理不会并发执行。测试不打开物理相机，不加载大模型，不使能真机。
禁用第三方 pytest 插件自动加载，避免当前 shell 的 ROS 插件依赖干扰这组独立测试。
