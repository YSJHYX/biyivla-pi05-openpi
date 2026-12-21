# π0.5 → RM65 + SG100 真机执行

**腕部相机方向（2026-12-17，用户在实机确认后决定）**：HF 数据集里的腕部图像是相机帧在导出时转了 180° 的结果，所以推理时给策略看的腕部帧也转 180°——推理中腕部相机视角方向与 HF 仓库内腕部相机数据方向相同。这是 `run_pi05_real.py` 的默认行为（`WRIST_INPUT_ROTATION_DEG = 180`），只作用于发给策略的帧；`--wrist-input-rotation-deg 0` 让策略看相机原样的帧。归档目录不受影响。

**G7 手部接管（`--g7-dagger`）的起始模式（2026-12-17，推送前最后一轮）**：接管以操作者配置的抓握形态起始，没有默认值。给 `--dagger-mode {1,2,3,5,6}`（AVP 的抓握形态：1 自由 FREE、2 全握 HAND、3 三指 CLAW、5 捏取 PINCH——电机任务、6 双指 TWO_FINGER；SG100 的 MODE7 是电机控制模式，不是其中之一），或由控制台以 `--policy-grasp-mode` 声明并经策略服务转发。两处都没有时，客户端在连接任何相机或设备之前、任务准备阶段问一次（有终端）或带这条提示拒绝启动（没有终端）；控制台则在页面的“G7 接管起始模式”里选择。控制回路里没有任何等待人的地方。没有可信的模式读数时接管照常进行，并记为不可信（`operator_declaration`）。
**结束**：回初始位后按 2（全握）。有实测手部姿态时由它确认；本部署没有可用的姿态测量时（生产现状，`F_FB_PENDING`）以“会话确认 + backend 对本次请求的回执”结束，如实记为未经实测确认；有测量而读数缺失、过期或无效是反馈故障，拒绝结束。按回执结束的接管在本地保存为 RAW episode；数据工程导出默认以 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT` 排除它，现场人员可以在数据工程 UI 的导出步逐个确认其结束方式后导出，来源记录如实写明结束方式与“由现场人员确认”（来源契约 v5，2026-12-21 你的要求）。完整启动命令见下文“G7 手部接管”一节；控制台一侧见 `scripts/biyi_web/G7_OFFLINE.md`。以上只在假设备与替身数据上验证，未上真机。

`run_pi05_real.py` 把 BIYIVLA 推理服务返回的 `actions[50,17]` 接到
AVP-SG100 已有的真机控制入口：

```text
D455 head RGB + D405 wrist RGB + state17
                  │
                  ▼
       standard / RTC WebSocket server
                  │ actions[50,17]，checkpoint 绝对弧度
        ┌─────────┴─────────┐
        ▼                   ▼
   [0:6] RM65          [6:17] SG100 SDK_user_rad
   send_joint_target   restricted_backend.submit
        │                   │
  已有 100 Hz CANFD     已有 MODE7 / F_cmd
  sender + limiter      + allowlist/slew 路径
```

除下文"手部保持"对 thumb_j2 / index_j2 的钳位外，客户端没有增加动作限幅、滤波、
IK、retarget 或新的安全控制器。RM65 和 SG100 的参数、启动位姿、anchor/enable 与
退出顺序取自 `AVP-SG100/sg100_teleop/sim/run_avp_arm_hand_sim.py` 当前真机路径。
动作行由客户端以 30 Hz 提交；RM65 后端仍由自己的 100 Hz sender 插值/发送。

不要同时启动 AVP teleop runner。两套进程不能同时拥有 RM65/SG100 command
authority。

## 一次性安装客户端依赖

推理服务和真机客户端分开运行。真机客户端使用已经包含 RealSense、RealMan、
SG100 SDK 的 `avp_sg100` 环境，只补充 OpenPI WebSocket 客户端的小依赖：

```bash
cd /home/khan/biyivla-pi05-openpi
/home/khan/miniconda3/envs/avp_sg100/bin/python -m pip install \
  -r scripts/biyi_real/requirements.txt
```

脚本直接从本仓库 `packages/openpi-client/src` 导入客户端，不要求在 AVP 环境中
安装完整 OpenPI/Torch/JAX。

## 标准推理

Terminal 1（模型环境）：

```bash
cd /home/khan/biyivla-pi05-openpi
python -m scripts.biyi.infer_pi05 \
  --checkpoint-dir /path/to/pi05_biyi_stage1/checkpoints/<run>/<step> \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 8000
```

Terminal 2（AVP-SG100 真机环境；替换相机序列号和任务指令）：

```bash
cd /home/khan/biyivla-pi05-openpi
/home/khan/miniconda3/envs/avp_sg100/bin/python -m \
  scripts.biyi_real.run_pi05_real \
  --server-host 127.0.0.1 \
  --server-port 8000 \
  --arm-ip 192.168.1.18 \
  --hand-port /dev/ttyUSB0 \
  --head-serial 333422300281 \
  --wrist-serial <D405_SERIAL> \
  --prompt "<训练数据中对应的任务指令>"
```

启动流程沿用 AVP-SG100 双真机流程：

1. 相机和两个 SDK 连接；SG100 进入 realtime MODE_NULL。
2. SG100 到 `thumb_j2=-31°`、其余为 0；RM65 以 `rm_movej` 到已验证启动位姿。
3. SG100 用同一 checkpoint/SDK-user 目标做 MODE7 zero-output anchor。
4. 在 command authority 关闭时先获得第一块 `[50,17]`。
5. 终端按 Enter 后执行原来的 A-enable 顺序并开始 30 Hz 动作。
6. Ctrl-C 使用原来的 disable → passive/slow-stop → disconnect 方法退出。

默认每执行新块的 8 行就异步请求下一块。等待推理期间继续执行旧块；响应到达后
按实际经过的 30 Hz tick 丢弃新块头部对应行，避免把过期动作重新执行。

## RTC 推理

客户端不变，只把 Terminal 1 换成 RTC 服务：

```bash
python -m scripts.biyi.infer_pi05_rtc \
  --checkpoint-dir /path/to/pi05_biyi_stage1/checkpoints/<run>/<step> \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 8000
```

客户端从 server metadata 自动识别 `rtc=true`。每次请求把当前未执行的 17D tail
作为 `action_prefix`，用已测 round-trip latency 的 EWMA 估算
`inference_delay`；收到响应后仍按实际消耗 tick 对齐。

标准和 RTC 客户端均不以跨 chunk 的模型目标差值拒绝 SG100 命令；新绝对目标
继续通过原有 `4 rad/s` 速度斜坡接近，不会触发 `PER_CYCLE_DELTA_EXCEEDED`。

## G7 手部接管（`--g7-dagger`）

标准或 RTC 推理的 Terminal 2 命令，在原有参数后面加这一组（替换手套串口、闭合量
标定证据记录和两个路径）：

```bash
cd /home/khan/biyivla-pi05-openpi
/home/khan/miniconda3/envs/avp_sg100/bin/python -m \
  scripts.biyi_real.run_pi05_real \
  --server-host 127.0.0.1 \
  --server-port 8000 \
  --arm-ip 192.168.1.18 \
  --hand-port /dev/ttyUSB0 \
  --head-serial 333422300281 \
  --wrist-serial <D405_SERIAL> \
  --prompt "<训练数据中对应的任务指令>" \
  --g7-dagger \
  --glove-port <G7_SERIAL_PORT> \
  --closure-evidence <闭合量标定证据记录.json> \
  --dagger-mode 5 \
  --dagger-socket <私有目录>/runner.sock \
  --dagger-raw <接管录制目录>
```

`--g7-dagger` 让这个客户端打开 G7 手套，并经 `--dagger-socket` 上的私有 Unix 套接字
接受控制台的接管；不给它时上面这些接管参数一律报错。必需的是：`--glove-port`
（与 `--hand-port` 不是同一个口）、`--closure-evidence`、`--dagger-socket`、
`--dagger-raw`，以及起始抓握模式 `--dagger-mode {1,2,3,5,6}`（5 是电机任务的捏取；
既没有它、策略服务也没有转发控制台的模式时，有终端的启动在连接设备前问一次，
没有终端的启动直接拒绝）。套接字所在的目录要先建好：属主是当前用户、权限 0700；
套接字文件本身不能已存在。接管的 episode 录在 `--dagger-raw` 之下。

闭合量默认取校准后的食指弯曲（`index_flexion`）。要用拇指尖–食指尖距离时显式写
`--closure-source aperture`，并同时给出 `--aperture-neutral-mm <张开>` 与
`--aperture-active-mm <捏紧>`；这两个参数在默认来源下是错误。`--closure-evidence` 是
`scripts/biyi_real/make_closure_evidence.py` 写的记录（`g7-closure-evidence-v1`），由这只手的
真实捏合录制的回放报告（`scripts/biyi_real/g7_mode5_replay_check.py`）生成，运行时逐份重新核对，
合成自检报告不算证据。记录按闭合来源判定（2026-12-21，按你的要求改正；此前两种来源都按食指弯曲
那一路判定）：`index_flexion` 的记录要求回放报告里的食指弯曲闭合量随闭合单调、到达两端并停留；
`aperture` 的记录要求同一录制里的拇指尖–食指尖距离经过本次两个端点映射后到达两端并停留。
2026-12-15 的真实录制（take_01）在后一项上通过、在前一项上不通过（食指弯曲闭合量最高到 0.70），
所以现有的真实录制只能生成 `aperture` 的记录。记录以相对路径引用同目录下的回放报告，两者一起走；
仓里带着这样一份：`scripts/biyi_real/closure_evidence/right_g7v2_pinch_2026-12-15/`（右手 G7，
端点 108.57 / 8.51 mm，拉取后直接可用；给另一只手套生成一份的做法见该目录的 README）。上面
命令里对应的三项是 `--closure-source aperture --aperture-neutral-mm 108.57 --aperture-active-mm 8.51`
和 `--closure-evidence scripts/biyi_real/closure_evidence/right_g7v2_pinch_2026-12-15/closure-evidence.json`。
手套 SDK 目录默认取 `$G7_SDK_DIR` 或 `~/G7_sdk_1.2.8.7_linux_x86_64`，可用
`--glove-sdk-dir` 指定。`--g7-dagger` 下手部保持强制关闭。

实际使用时不手动拼这条命令：控制台以 `--dagger-live` 启动后，每次启动真机客户端都会
新建私有目录、传入自己的套接字并拉起本客户端，接管也从控制台发出（控制台的命令见
`scripts/biyi_web/G7_OFFLINE.md` 的“实物接管路径”）。这条路径只在假设备上验证过，
未上真机。

## 手部保持（thumb_j2 / index_j2）

电机任务的示教只有一组合手预设值：`thumb_j2 = -30°`、`index_j2 = 84.59°`
（`SDK_user_rad`），合手后保持不变直到松手；握力来自手指被电机挡住产生的位置
误差。客户端对这两个维度做钳位（`scripts/biyi_real/hand_hold.py`）：

- 策略把两指同时命令到预设值 ±20° 以内时，两指立即钳到预设值并进入保持。
- 保持期间两指始终发送预设值；既不接近预设值、也不算张开的目标同样按保持处理。
- 策略命令张开（`thumb_j2 <= -70°` 且 `index_j2 <= 40°`）时释放。从当前行起连续
  5 行都是张开即视为松手：动作块里接下来的行就是张开时，第一行张开就释放；
  块尾只剩几行或后面又合上时，按已执行的连续 5 个 tick 计数。因此短暂的张开
  毛刺不会让手松开，而真正的松手不增加延迟。

机械臂和其余 9 个手部关节不受影响。pi05 默认开启；预设值来自电机任务数据，
用其他任务的 checkpoint 或需要对照时加 `--no-hand-hold`。释放所需行数可用
`--hand-hold-release-ticks` 调整。进入和释放会打印 `[HAND-HOLD] engaged|released`，
每秒的 `[CONTROL]` 行带 `hand_hold=`。g05 不应用该逻辑。

## state17 的 SG100 状态来源

RM65 state 始终来自 `RM65RealBackend.joint_state()` 的真实反馈。SG100 state 严格
以 checkpoint 的 `SDK_user_rad` 为准：启动目标之后，使用最近一次已发送目标的
checkpoint-domain command proxy。客户端不再自动切换到 canonical feedback，也不
对 checkpoint 手部动作应用 `F_cmd` 符号变换。

未验证的 SDK callback 不会覆盖这个 checkpoint-domain command proxy。

## 离线检查

不连接真机的调度/维度测试：

```bash
python -m pytest scripts/biyi_real/runtime_test.py -q
```
