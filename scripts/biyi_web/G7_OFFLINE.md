# G7 离线验收

π0.5 隔离工作树 pi05-g7-web 基于 e0780be，AVP g7-offline 基于 966d0fd。前者包含未发布的配套仲裁依赖。两仓修改已于 2026-12-21 推送（OpenPI 去它的 fork `main`，AVP 去 `Biyi`），未部署；实物接管路径已接入推理线路和控制台（见下文“实物接管路径”），但只在假设备上验证过，没有整机运行。现用 checkout 和本机 data-engineering 源码未修改。

## 复测

测试文件不放在任何一棵工作树里，也不进本地提交。它们在 /data/projects/g7_dagger_scratch/tests，由同一个入口按组运行，运行时不向工作树写文件。测试自行创建本机临时 HTTP、私有 Unix IPC、独立 mock 进程和合成图像，不需要实际设备。

```bash
/data/projects/g7_dagger_scratch/run_tests.sh            # 全部五组
/data/projects/g7_dagger_scratch/run_tests.sh session    # G7 会话、零贴拢接管、手套取时、捏合闭合、臂发送归档
/data/projects/g7_dagger_scratch/run_tests.sh tool       # 手套 + SG100 排练工具（进程内，dry-run）
/data/projects/g7_dagger_scratch/run_tests.sh web        # 离线 DAgger 钩子、Web 控制台、生产循环 mock、RAW 干跑、前端、实物接管路径（假设备）
/data/projects/g7_dagger_scratch/run_tests.sh data       # data-g7-offline 的 hand-only 导出
/data/projects/g7_dagger_scratch/run_tests.sh mask       # 暂停中的 mask 训练路径 CPU 单元检查
```

2026-12-15 最终代码：session 96、tool 22、web 94（其中实物接管路径 14 项：生产 _run_control_loop、真实 CheckpointSG100Backend 加假驱动与假手套、私有套接字协议、参数校验、控制台参数）、前端 24 加实物文案 5、data 79（3 跳过）、mask 15，全部通过。pi05-g7-web 自带的测试另按 CI 的方式（路径上没有 AVP 包）运行：参数解析与默认校验不依赖 AVP 包，只有真正给出 --g7-dagger 才加载 g7_dagger。各组串行执行，并行会因机器负载让前端用例超时。两棵树原有的既有测试（g7-offline 的 sg100_teleop/tests、pi05-g7-web 的 scripts/biyi_web/server_test.py 与 scripts/biyi_real/runtime_test.py、data-g7-offline 的 tests）仍按原方式在树内运行；AVP 侧的命令带 SDK ABI 编译探针，但不打开 SDK 设备连接。

## 闭环范围

单项集成测试 test_http_ipc_production_loop_modes_and_same_recording 串联真实 Web HTTP、私有 IPC、独立进程中的生产 _run_control_loop mock 和 AVP BoundedMediaWriter。页面按钮另由 Node DOM 模拟器调用并发送真实 HTTP，浏览器渲染未验收。

正常 Mode 5 接管自动准备 recorder 和两端锚点，不要求另按 C/A。闭合量先经过两端锚点映射：以接管时的闭合量为界，向下的部分走到完全张开，向上的部分走到完全合拢，都从接管时的 index_j2 出发（见排练工具一节）。接管不要求策略的手部达到 PINCH 预设姿态（2026-12-15 按用户说明修改：模型学的是 Mode 5，手已经在 pinch 姿态，只是不在零位）：接管即时生效且手不动，首个命令等于策略留下的姿态，电机仍留在指间也不会被贴拢。此后模式固定的关节原样保留策略留下的值；每个由闭合量驱动的关节（PINCH 的 index_j2、thumb_j2）以自己的当前位置为锚点做两端映射：闭合量 0 回到预设的完全张开，1 到预设的完全合拢，中间线性穿过锚点，所以不会被拉回预设自身的耦合曲线；只有超出预设行程的那部分余量在锚点处保持、向两端线性消去。策略把某个关节推到 canonical 范围之外时（厂商范围比 canonical 宽不到 0.16°），接管时把它收回范围内，这是唯一的动作。平移后的目标仍受 canonical 限位裁剪。请求的模式切换落在预设本身，接管时继承的量随之清零。回位判定使用 0.10 rad 邻域，因为回位由策略自身完成。策略仍每步提供完整 17D，模式键没有机械臂操作权，手部由同一个模拟 backend.submit 发送。1=FREE、2=HAND、3=CLAW、5=PINCH、6=TWO_FINGER。4 按既有源码属于 SCRIPT 控制源，G7 在线纠正不适用，前后端均拒绝并说明。键盘仅在会话持有者启用操作权且焦点处于控制面板时有效，输入框和可编辑区域不截获。

模式过渡复用已有 GraspModeController 和 JointCommandFilter。人工纠正同样经过默认参数的 JointCommandFilter：共享 ClosureSignalConditioner 的闩锁在松手时一步释放，过滤后成为与 AVP 线相同的 4 rad/s 斜坡，记录的是生效命令。Mode 6 固定 index_j1 的 π/2 预设在离线适配内受既有 canonical 1.57 上限约束，没有放宽边界。反馈和目标均确认后才记录 mode_event，包含请求/生效单调时间和 generation。过渡、固定预设与收尾没有专家标签，模式切换不自动停录。回位由模拟策略自身预定轨迹产生，任务完成后等待初始位置，按 2 并确认实际 HAND 生效，最后手动结束同一条录制。结束录制不恢复旧策略手部块。

手套取时：会话曾要求 0 <= now − 帧时间，而 now 由调用方在 poll 之前取。G7 以 125 Hz 解码，一帧落在两者之间就比 tick 更新，会被判成 G7 unavailable 并终止接管（回放里每拍约 0.6% 的概率，真机接管几秒内必然中断）。现在按 max(now, 帧时间) 判手套新鲜度并交给控制器，帧时间领先超过 66.7 ms 才视为时钟故障。回放实测：每拍所用帧的年龄 0–8.0 ms（均值 3.9 ms），每拍跳过 2–5 帧，行时间戳间隔 33.8 ms，频率本身不构成时间戳问题。

缺/过期 G7、断连、失去 Web 心跳和录制失败拒绝启用或锁存故障。普通停止、急停与结束录制分开。不带开关的控制台拒绝 DAgger 启用；显式模拟控制台拒绝真实相机、模型、设备和旧整机交权流程启动；--dagger-live 控制台只多出 G7 手部接管，其余真机操作不变。

## 数据干跑

首条已接受的人工纠正才保存观察、实际动作和 RGB。行内同时保留 canonical 的 observation 与手部目标；action 的手部 11 维是检查点 backend 实际接收的 SG100 SDK-user 弧度，由 SG100HardwareMap 在边界转换一次（index_j1、middle_j1、little_j1 取反），policy_state 记录策略当拍实际看到的状态，导出前逐行核对二者关系。臂时间戳来自 backend 的 ArmCommandSent（限幅后命令与发送时间），按 command_bundle_id=控制拍号写入 arm_commands.jsonl；导出时每拍取首次发送，与发布时刻相差 0–100 ms 才算有效，缺失或迟到的拍记为无效臂命令，没有发送报告的 backend 回退为标注 publish_proxy 的发布时刻。测试将同一录制的观察、实际发送命令、相机帧和时间戳通过现有 RAW atomic writer、RAW validator（v4，robot_qcmd_hand_domain=sdk_user_rad）和 build_curated_episode 运行，统一时间戳取手、臂两个命令分量之后。设备说明与校准字段来自明确的合成测试 scaffold，不能作为实物验据。

hand_only_v1 显式保存 bool[N,17] expert_action_mask 和 mode generation。RAW→curated 拒绝缺掩码、臂标签和未声明契约的掩码。模式/来源边界及无人工纠正段不进入训练窗口，策略臂命令保留作为记录，臂掩码恒 false。旧数据来源仍为 unknown，不猜测来源，不强制旧数据使用新契约。

合成 RAW 标记 SYNTHETIC_TEST_ONLY、hardware_execution=false、training_ready=false。curated 保留 simulation=true、来源与掩码，并添加 MASK_AWARE_TRAINING_LOADER_NOT_CONNECTED 阻塞。training_manifest 对新契约不给可训练窗口。

## 发布门槛

本机 data-g7-offline（独立于现用 data-engineering 3881cc8）现已支持严格的 hand_only_v1 schema。联合验收设置 G7_DATA_ENGINEERING_ROOT=/home/heymandex2025/data-g7-offline 和 G7_LEROBOT_PYTHON=/data/projects/biyivla_pi05/openpi/.venv/bin/python 后，使用原 capture manifest 明确核对 G7 来源，保存 dagger/online_takeover/glove provenance，并生成官方 LeRobot v2.1 可读的独立检查产物。

检查产物使用 recorded_action 特征和逐步掩码 sidecar，没有标准 action 标签列。默认旧 loader 与发布 validator 拒绝该产物，合成标记、training_ready=false 和 publication_allowed=false 保留。模式段对应最终 episode 索引，窗口不跨 generation，读取器核对源哈希与逐步掩码。标准 clean_demo 行结构未改变。正式 mask-aware 训练 loader/loss 仍未接入，不能把检查产物当作训练可用数据。

生产 runner 的手部域为 SDK-user，G7 会话为 canonical；循环只在检查点边界用 SG100HardwareMap 转换一次。排练工具的两次实物运行表明 SDK 回报在 SDK-user 域跟随所发目标，canonical 反馈映射本身仍未验收。离线注入仍只接受四个 offline_simulation 设备；真机循环的接管只能由 --g7-dagger 启动的专用 runner 携带，任何模拟标志都产生不了它。真实 G7 校准稳定性、SG100 canonical 反馈、延迟、碰撞与设备安全联锁均未验收。必须先固定两仓版本化输入/数采/仲裁协议并联合验证，再另行获准进行真机现场验收。当前不得单独发布 π0.5 仲裁依赖至 main。

## G7 捏合信号（离线设计，未接入任何入口）

AVP 的 CLAW/PINCH closure 取自食指 MCP 弯曲角，需要食指掌骨点；G7 没有掌骨传感器，g7_joints_to_hand 沿手掌轴猜测掌骨。在实录 /data/g7_takes/take_01 上这条线路 closure 最高 0.70，闩锁从未触发。g7-offline 的 sg100_teleop/tracking/g7_pinch_closure.py 改用拇指尖–食指尖距离：经过与每个 AVP 特征相同的 UnidirectionalCalibration 归一（neutral→0、active→1、截断），下游 ClosureSignalConditioner 与 GraspModeController 不变，因此记录值只是 closure 的函数，仍落在预设保证的范围和 task-1 训练集的手部数值范围内。按余弦定理，该距离与食指指节处两指尖的夹角近似成正比，五轮捏合内两种归一相差不超过 0.06（rms 0.02–0.03）。同一实录的结果：张开 0.000，捏紧保持 1.000（index_j2 84.59°、thumb_j2 −30°），没有逆向跟随。ApertureClosureController 可替换 DirectHandController 交给 OfflineIntervention；neutral/active 需按人标定（take_01 为 113.19 mm / 8.59 mm），CLAW 及其他模式未验证。离线检查脚本是树外的 /data/projects/g7_dagger_scratch/g7_pinch_closure_check.py。

## 手套 + SG100 排练工具（仅测试，不在管线内）

sg100_teleop/run_g7_takeover_check.py 只接 G7 手套和 SG100，不接臂、相机和策略（臂固定在零位），Web 控制台和 π0.5 runner 都到不了它。用途是在实物上检查既有链路 G7 → 特征 → 标定 → 闭合量 → GraspModeController → JointCommandFilter → SG100RestrictedAVPBackend → SG100 对 Mode 5 的遥操，并走一遍真实的 OfflineIntervention 接管。默认 dry-run 打开任何设备：--replay 把 vendor replay.csv 按原速率送入同一条链路，手端是回显所发命令的模拟 SG100。实物必须显式给出 --hand-backend real --hand-port <SG100 口> --glove-port <G7 口>，两个口不能相同。SG100 驱动连接时照旧取工位运动锁 /var/lib/biyi-motion/station-v1；没有预置锁文件的机器在打开任何设备、写任何日志之前就拒绝并说明（预置和每次运行后的恢复由工位管理员按 web_ui/README 的“同机运动仲裁”执行）。2026-12-15 起操作者可以显式加 --no-station-lock：本次运行不取工位锁，预置检查随之跳过，日志里有一行 [STATION] 说明；此后没有任何代码检查是否有其他发送方、机器是否重启、手是否已停。

操作顺序 C 锚定（零输出）、A 使能、P 收敛到模式姿态、T 接管（此刻不动），之后 1/2/3/5/6 切模式、done、stop，D 释放、E 急停、Q 退出。每次运行用一个尚不存在的日志目录。P 和 T 会打印当时的手套闭合量和两端锚点；把 g7_intervention.TAKEOVER_ANCHORING 设回 relative 时，T 另说明 index_j2 从这里最多能合到多少度。没有 P 到位时 T 被拒绝；急停后只有重启才能重新锚定。走指尖距离时 M 随时打印当前拇指尖–食指尖距离（毫米），换人时用它读张开和指腹相接两个端点，再传给 --aperture-neutral-mm / --aperture-active-mm；原始距离可以越过两端（take_01 为 6.9–116.5 mm），只有闭合量被截到 [0, 1]。每拍写 ticks.csv：阶段、闭合量、生效手部命令（canonical 弧度）、发给 SDK 的目标（度）、手回报（度）及两者之差、所用帧龄、指尖距离；结束时写 summary.json。

take_01 回放的结果（2026-12-15）：闭合量走指尖距离（113.19 mm / 8.59 mm）时全程无拒绝，接管偏差 0.00076 rad、无裁剪，闩锁 348 拍，index_j2 到 84.59°、thumb_j2 到 −30°；闭合量走既有 AVP 标定时机械上同样跑通（切模式、结束都正常），但闩锁从未触发，index_j2 最高 70.2°。当时用的是相对锚点：接管时的闭合量握住当时的 index_j2，只有闭合量加锚点偏移达到 1 才走满行程。限制：模拟手把所发命令原样回报，回报误差恒为 0。

首次实物运行（2026-12-15，/data/g7_takes/take_02/real_aperture，SG100 /dev/ttyUSB0、G7 /dev/ttyACM0，166 s）：30 Hz 节拍稳定（拍间隔中位 33.5 ms、最大 43.3 ms，无一拍超过 66.7 ms），无拒绝，零贴拢在实物上成立（接管偏差 0.00087 rad，无裁剪），闩锁 516 拍。操作者读数：张开 108.57 mm、捏紧 8.51 mm，与默认端点一致。按 T 时手套闭合量为 0.585，相对锚点使 index_j2 最多只能到 54.8°（实测 51.5°，thumb_j2 −63°），这是“没有捏紧”的原因，不是标定或手的跟随问题；同一规则也在生产会话里。SDK 回报与所发目标在 SDK-user 度下逐关节对比（接管期间）：回报滞后约 2 拍（67 ms），目标平稳的 651 拍上误差均值不超过 0.11°（little_j1 +0.83°），最大 0.64°；这是 F_fb 与 F_cmd 在 SDK-user 域一致的首份实物证据，canonical 映射仍未验收。无人下发命令时回报是原始计数（释放后出现上千度的数），汇总因此只统计已发送命令的拍。166 s 内出现两次 RS485 CRC 错误，summary.json 的 hand_crc_errors 记录计数。

第二次实物运行（2026-12-15，/data/g7_takes/take_02/real_aperture_02，3882 拍）：同一相对锚点下走完整条流程（T 接管、捏合、done、2、stop 到 finished），无拒绝，接管偏差 0.001 rad，会话 2261 行中 753 行为人工纠正；闭合量到 0.944 时 index_j2 只到 62.59°（回报 62.50°），再次确认封顶来自锚点而不是手。用户据此确认：接管时 SG100 通常已经捏了一半。现在 TAKEOVER_ANCHORING = "two_sided" 是生产会话和排练工具的默认：接管时的闭合量 c0 仍然握住当时的 index_j2（不动），低于 c0 的闭合量线性走到完全张开，高于 c0 的线性走到完全合拢，因此从任何闭合量接管都能走满行程；代价是人手的闭合量刻度被重新映射，接管时手套已经完全张开（c0 = 0）的那只手无法再把手张开。relative 映射保留为可选项。take_01 回放以 two_sided 走完（锚点闭合量 0.008、握住 0.339）。当天的两端锚定只对 index_j2 成立，thumb_j2 相对耦合曲线的偏差会在 0.15 的闭合量行程内被拉回；同日晚些时候改为每个驱动关节各自锚定并取消姿态门槛（见闭环范围），这一版只在树外检查里跑过，没有在实物上运行过。操作规则相应改为一条：接管前让手套闭合量接近手爪当前的闭合量，接管后先向哪边动都行。

## 实物接管路径（--dagger-live，未整机验收）

2026-12-15 接入，仅在假设备上验证：生产 _run_control_loop、真实 CheckpointSG100Backend（限速与范围裁剪都是真代码）、假的臂、相机、策略和手套；臂、相机、策略、工位锁和 G7 实物都没有在这条路径上运行过。

启动控制台（在仓库根目录；替换手套串口和闭合量标定证据记录）：

```bash
bash scripts/biyi_web/run.sh \
  --dagger-live \
  --glove-port <G7_SERIAL_PORT> \
  --closure-evidence <闭合量标定证据记录.json> \
  --dagger-mode 5
```

`--dagger-live` 必须带 `--glove-port`（真机 runner 要求它与 SG100 的口不是同一个）。`--closure-evidence` 是 `scripts/biyi_real/make_closure_evidence.py` 写的闭合量标定证据记录（`g7-closure-evidence-v1`），控制台原样转给真机 runner，没有它接管不会开始。仓里带着一份：`scripts/biyi_real/closure_evidence/right_g7v2_pinch_2026-12-15/closure-evidence.json`（右手 G7，`aperture` 来源，端点 108.57 / 8.51 mm，拉取后直接可用；给另一只手套生成一份的做法见该目录的 README）。用它启动控制台（在仓库根目录；替换手套串口）：

```bash
bash scripts/biyi_web/run.sh \
  --dagger-live \
  --glove-port <G7_SERIAL_PORT> \
  --closure-source aperture \
  --aperture-neutral-mm 108.57 \
  --aperture-active-mm 8.51 \
  --closure-evidence scripts/biyi_real/closure_evidence/right_g7v2_pinch_2026-12-15/closure-evidence.json \
  --dagger-mode 5
```

记录按闭合来源判定（2026-12-21 按你的要求改正；此前两种来源都按食指弯曲那一路判定，现有的真实录制因此生成不了任何记录）：`index_flexion` 的记录看回放报告里食指弯曲闭合量的三项检查，`aperture` 的记录看同一录制里拇指尖–食指尖距离经过本次两个端点映射后的行程（两端都要到达并停留）。2026-12-15 的真实录制（take_01）只能生成 `aperture` 的记录：食指弯曲闭合量最高到 0.70，到不了闭合端。起始抓握模式三处任选其一：启动时的 `--dagger-mode {1,2,3,5,6}`（5 是电机任务的捏取；它是控制台级配置，优先于页面为本次任务选的模式）、页面的“G7 接管起始模式”，或 `--policy-grasp-mode`（经策略服务转给真机客户端）；三处都没有时真机客户端不会被启动，并提示先选模式。闭合量默认取校准后的食指弯曲（`index_flexion`）；要用拇指尖–食指尖距离时显式写 `--closure-source aperture`，并同时给出 `--aperture-neutral-mm <张开>` 与 `--aperture-active-mm <捏紧>`，这两个参数在默认来源下是错误。可选项：`--glove-sdk-dir`（默认 `$G7_SDK_DIR` 或 `~/G7_sdk_1.2.8.7_linux_x86_64`）、`--dagger-raw-dir`（默认仓库根下的 `data/g7_dagger`）。之后照常启动模型、相机、真机客户端并使能；每次启动真机客户端都会在录制目录下新建一个 0700 私有目录，真机 runner 以 --g7-dagger 打开手套并在该目录里建私有 Unix 套接字，协议 g7-dagger-live-v1（runner 一侧的完整参数见 `scripts/biyi_real/README.md` 的“G7 手部接管”）。控制台客户端只接受这一种协议，模拟客户端只接受 g7-dagger-sim-v1，互相连不上。--g7-dagger 下 hand hold 强制关闭。

操作：真机客户端使能并稳定后，面板显示“实物 · 手套闭合量 …（指尖 … mm）· 手爪闭合量 …”，点“接管”即从策略手里接过 SG100，之后与模拟流程相同（模式键、done、回初始位后按 2、确认后结束）。结束后手保持在最后姿态，策略继续控制臂，直到点“停止执行”；停止会先关闭录制再让真机客户端按 Ctrl-C 流程退出。一次真机运行只能接管一次。急停按钮走原有真机急停，再把 runner 锁存。

边界与保护：策略始终拥有臂，接管首拍等于策略留下的手部姿态；接管不要求策略的手部接近模式预设（见闭环范围）：形态关节保留策略的值，闭合量驱动的关节各自从当前位置延续；首拍被拒（手套没有新帧等）时什么都没有发送，所以只拒绝这次接管，策略照常运行，面板显示“上次接管被拒”和原因，可以再试。手部后端、4 rad/s 限速与 max_cycle_delta_rad=None 都与策略自己的路径相同，没有为接管另建后端。提交值在转换处预先裁到手部后端自己的 SDK-user 范围：canonical 范围在七个关节角比厂商范围宽 0.02°–0.16°，由后端自己裁会让确认回执与提交值相差最多 2.8 mrad，模拟手原样回显所以此前看不到；现在回执与提交值一致到 1e-9。记录的 action 是后端确认的 SDK-user 命令，清单写 simulation=false、hardware_execution=true、training_ready=false；arm_commands.jsonl 来自 RM65 的 ArmCommandSent。控制台 2.5 s 没有 status 请求（页面关闭或机器卡顿）即终止接管并退出真机客户端；录制器就绪探测失败、手套没有新帧或姿态不符时只拒绝这次接管，策略照常运行；接管生效之后的任何故障才终止真机运行。控制台停止与急停按正常退出处理，其余故障保留错误退出。工位锁：真机 runner 和 SG100、RM65 驱动默认照旧取 /var/lib/biyi-motion/station-v1 的锁；控制台以 --no-station-lock 启动（或直接给 runner 这个参数）时，本次真机运行不取锁，此后没有代码检查其他发送方、重启和手是否已停，由操作者确认。

仍需整机验收：G7 → 控制台 → 真机 runner 的时序与 30 Hz 节拍、真实相机帧龄、接管后拇指与食指从策略留下的位置延续是否符合预期、臂回初始位判定、急停与工位锁在这条路径上的行为、录制的实物 episode 能否通过 RAW validator（hand-only 导出目前仍只接受合成 episode）。

## 第二轮修复后的边界（2026-12-16/17；全部只在假设备和替身数据上验证）

- **Mode 5 的闭合来源**：生产默认 `--closure-source index_flexion`——经校准的食指 MCP 弯曲角，与原 AVP Mode 5 相同：单个闭合输入，联动 thumb_j2 与 index_j2，保留原来的闭合方向、关节语义和 thumb_j2 的 −30° 闭合锚点；这条链（`DirectHandController`）里没有指尖距离。`--closure-source aperture` 是显式分支：闭合量取拇指尖–食指尖距离，按人标定（`--aperture-neutral-mm` 张开、`--aperture-active-mm` 捏紧，必须显式给出，没有默认回退；原始距离可越过两端，闭合量截到 [0, 1]），由 `ApertureClosureController` 驱动，排练工具的两次实物运行用的是它。这个显式分支在 live 控制台上也可用；是否只准排练工具使用是保留给用户的决定（第二轮交付 `OPEN_DECISIONS.md` D14）。
- **两端锚定**：`g7_intervention.TAKEOVER_ANCHORING = "two_sided"`。每个由闭合量驱动的关节（PINCH 的 index_j2、thumb_j2）以接管时刻自己的当前位置为锚点：闭合量 0 回到预设的完全张开，1 到预设的完全合拢，中间线性穿过锚点，所以接管时手不动，从任何闭合量都能走满行程；形态关节保留策略留下的值；厂商范围比预设窄的关节停在厂商端点，不算故障；Mode 6 的 index_j1 预设超出厂商端点的部分停在端点。接管后持续顶在限位上不产生纠正（记录的是生效命令，顶在限位就没有变化），松开后才重新跟随。`relative` 锚点保留为可选项。
- **可信模式来源与用户要求的放宽（2026-12-17，用户要求）**：π0.5 只给 17D 动作，不报告抓取模式、模式事件或手部姿态；SG100 MODE7 回调到关节角的映射未验收（`F_FB_PENDING`）。可信的模式读数只有一种——策略自己报告它这段手部动作所遵循的模式（`policy_output`）——今天没有任何 π0.5 服务给出它。**用户要求（2026-12-17）：可信模式来源不应卡住真机上的快速测试和正常使用，尽量放宽。** 所以 live 接管不再因为缺可信读数被拒绝：有可信读数时以它为准（声明与它不符会被报告，不再拒绝）；没有时依次取操作者的声明（先 `--dagger-mode`，再控制台 `--policy-grasp-mode` 经策略服务转发的声明；两者不一致取前者并报告）。**两处都没有配置时不再取 FREE**（推送前最后一轮改，见下一条“接管模式的选择”）。这样的模式记为**不可信**，并在三处写明依据：控制台状态（`grasp_mode.basis/note/relaxation`）、录制清单与 `status.json`（`grasp_mode_source`）、RAW episode 的 `metadata.json`（`grasp_mode_source`）。`simulated` 仍是只给离线检查的脚本来源，只有被明确告知接受它的 runner 才接受，从命令行启动的 runner 永远不接受；`sg100_control_mode`（电机控制模式）和 `posture_classification`（从关节角猜模式）永远不会被当作读数，读到时同样落到声明。读数超过 2 s 不更新（工程界限，未经硬件验证）视为过期，不再采用。离线检查和显式要求严格规则的运行仍可拒绝（`relax_mode_source=False`）。
- **命令确认与物理确认**：一拍记录的是 backend **确认接受的**位置命令（请求值，或限幅/范围裁剪后留下的值），不是手实际在哪。模式 2 的“结束”按状态逐项判定（`finish_evidence`，推送前最后一轮逐项补齐）：

  | 状态 | 结果 |
  |---|---|
  | 有实测姿态，且在 Mode 2（实测与本次请求最终被接受的命令相差 ≤ 0.02 rad，工程界限，未经硬件验证） | 完成，`finish_basis = measured_posture` |
  | 有实测姿态，但不在 Mode 2 | 不完成，`physical_state = not_reached` |
  | 本部署确实没有可用的姿态测量（生产现状，`F_FB_PENDING`；这是所连姿态来源的属性 `measurement_capability = none`，不从某一拍的空读数推断） | 允许完成：按用户 2026-12-17 的要求，结束取“会话自己的确认 + backend 对**本次** Mode 2 请求的回执”，记为 `finish_basis = session_confirmation_and_backend_acknowledgement`、`physical_confirmation = null`、`physical_state = unavailable`，绝不会记成“实测已确认” |
  | 有测量能力，但读数缺失、过期（> 100 ms）、断连、非有限 11D，或是未验收的 SG100 回调 | 反馈故障 `physical_state = feedback_fault`：拒绝结束（“the measurement this deployment makes is missing or unusable”），不当作“无传感器” |
  | Mode 2 只是软件状态：没有本次请求的回执（回执早于请求、请求后没有回执、被接受的不是最后一条命令），或没有会话自己的转换事件，或之后又切到别的模式 | 不完成，`finish_basis = null`；拒绝原因写明是哪一项 |
  | RM65 不在初始位，或臂反馈不健康（过期、控制器错误、发送线程停了） | 不完成：前者拒绝 finish；后者由设备联锁终止整次运行，录制不完整 |

  回执与请求的绑定：会话记住 backend 接受命令的时刻（`OfflineIntervention.commit(accepted_ns=…)`），只有晚于 Mode 2 请求时刻、且最后被接受的命令等于最后一条请求的回执才算数。机械臂离开初始位也不算结束。记录里任何东西都不会在 backend 回答之前被记成“已接受”。按回执结束的 live 录制算完整并写成 RAW episode。
- **正常结束与停止机器人的区别**：正常结束是 done → 等待 Mode 2 实测生效（期间可按 2）→ 臂回初始位 → finish，手保持在最后姿态、策略继续控制臂、录制正常收尾。停止（`stop`）和急停都会把接管和整次运行**作为未完成**结束：停止先让 runner 锁存，再由真机客户端停设备；急停先停设备再锁存 runner。Mode 2 等待期间的停止/急停同样以未完成结束。
- **RAW 版本与兼容边界**：live 接管归档为 RAW v4 `hand_only_v1`，录制完成时写下这次录制的身份（数组、媒体、元数据的内容摘要）。curator 读到带身份的 RAW 时逐项核对，任何一项变了就拒绝（`RAW_CHANGED_AFTER_RECORDING`）；旧 RAW 没有这份身份，则以第一次读取为准并标明 `first_read`。身份是进程自己的报告，不是外部签名。
- **RAW 保存完整性与正式训练准入分离（推送前最后一轮）**：按回执结束的接管（本部署没有姿态测量）照常在本地保存为 RAW episode，并且如实记录：`recording complete = true`、`finish basis = session confirmation + current backend acknowledgement`、`physical confirmation = unavailable`、`mode source trusted` 另记（模式来源与结束姿态是两个独立状态，数组 `takeover_finish_basis` / `takeover_physical_confirmation` / `takeover_mode_source_trusted` 与媒体旁 `metadata.json` 的 `finish`、`grasp_mode_source` 各说一遍；结束方式在 RAW 内容身份的摘要之内，事后改动会让它变成另一个 episode）。实测的样本记录实测结果；故障保持“不完整”，不归档。**保存 ≠ 可发布**：正式链路逐级放行同一条规则——AVP curator 把结束方式带进 curated metadata（`takeover_finish`，并把数组与 sidecar 对不上判为 `RAW_CHANGED_AFTER_RECORDING`），blocker 记 `FINISH_NOT_CONFIRMED_BY_MEASUREMENT`；数据工程导出按名字排除（同一个原因码），并且把 curator 带过来的结束方式与 RAW 数组本身再对一遍（`CURATED_FINISH_DISAGREES_WITH_RAW`），改 curated `training_ready`、`measured`、结束字段或 RAW 数组、sidecar、清洗报告中的任何一处都打不开；增量合并与本地发布校验、训练侧的 provenance 检查与 `freeze-dagger` 读同一份契约。模拟、替身与真机数据照旧隔离。普通 AVP 数采不受影响（这条规则只问接管数据的结束方式）。**后果**：生产今天接的是 `NoPostureSource`，所以现在真机上录到的每一次接管都是“仅回执结束”——保存、可追溯；数据工程导出默认不导出它（`FINISH_NOT_CONFIRMED_BY_MEASUREMENT`）。**2026-12-21 用户决定**：这样的接管可以由现场人员在数据工程 UI 的导出步逐个确认结束方式后导出——来源契约升到 v5（三仓同步），行里如实写 `finish_basis = session_confirmation_and_backend_acknowledgement`、`finish_physical_confirmation = null`、`finish_confirmed_by = operator`；没有现场确认的照旧排除，实测的样本照旧不需要人工确认。
- **归档不等控制线程的锁（推送前最后一轮）**：已结束接管的 RAW 归档由每拍开头的 `record_arm_events` 触发，这一处在 `select`/`committed` 之外、本身没有取锁界限；此前 `_archive()` 会无界等待 runner 的锁，控制台请求若在锁内卡住（例如状态快照遇到挂起的磁盘），控制线程自己会被卡在看见停止之前。现在 `_archive()` 在控制线程上不等待（锁被占就下一拍再试），清场阶段（`end_recording`）等 `RUNNER_LOCK_WAIT_S`，仍拿不到就把原因写进 `status.json`（“RAW episode was not written”）。除这一处外，正常控制回路里的录制 I/O 都有界：行队列最多等 `RECORDING_BACKLOG_WAIT_S`，媒体入队不等待，收尾、排空与归档都在别的线程；基于信号的急停会打断锁与队列的等待。停止与急停仍然先于任何新的运动，手与臂的停止互不阻塞，一侧异常不会跳过另一侧，臂的位姿、时间戳与健康来自同一个采样，G7 只提供手部纠正，SG100 只有一个硬件写者，RM65 继续执行策略，工位锁默认开启。
- **相机协议**：`/api/cameras/raw` 的帧头，前两个是旧的 `X-Frame-Timestamp-Ns`、`X-Frame-Number`，旧客户端照旧可读；其后是接管录制需要的 `X-Frame-Serial`、`X-Frame-Device-Timestamp-Ms`（相机自己的时钟，毫秒）、`X-Frame-Device-Clock`（时钟域）、`X-Frame-Role`。旧相机服务不给设备时间时帧照常提供给预览和策略，但接管被拒绝（相机时钟未验证），不会用编造的时间录制。时间倒退、帧号倒退、一次录制中相机身份或时钟域变化、一帧服务超过两拍，都终止接管。
- **来源验证**：provenance 行按来源契约逐行核对（契约、硬件执行、RAW 摘要与行区间、导出批次、相机变换、关节顺序），不一致的行被点名拒绝；接管数据集只由数据工程控制台声明为真机 DAgger 批次后产出，训练侧只读冻结快照。 **来源契约 v4（推送前最后一轮）**：每个 provenance 行必须写明 `finish_basis = measured_posture` 且 `finish_physical_confirmation = true`——只有 Mode 2 被实测姿态确认的接管才是训练数据；运行键 `source_run_key` 把 `finish_basis` 算在内，行里改了结束方式就不再对应自己的键。契约文本三仓各有一份、逐字节相同（OpenPI `src/openpi/training/source_contract.py`、AVP `sg100_teleop/data_collection/source_contract.py`、数据工程 `src/vla_data/contracts/source_contract.py`）。
- **模拟数据隔离**：合成替身带 `synthetic_stand_in` 标记（RAW 元数据、provenance、报告），导出、发布器、合并、loader、冻结快照的生产代码都拒绝带标记的来源；生产没有放行替身的开关。模拟控制台（`g7-dagger-sim-v1`）与 live 控制台（`g7-dagger-live-v1`）协议互不相认；模拟控制台禁止启动真实设备和模型，真机 runner 的接管只能由 `--g7-dagger` 启动。
- **快照冻结**：DAgger 快照由 `freeze-dagger` 冻结，冻结前先逐集检查表内容；lock 记录每个文件的大小与 SHA-256、provenance 契约和每次接管的内容。launcher、preflight、训练 loader、显存冒烟记录读同一个身份实现；冻结后任何文件变化都会被拒，trainer 读数据前先与 run manifest 绑定。链式快照只能新增接管，不能改动或丢掉已有的。
- **基础 Dataset 配对：正常数据永久豁免（2026-12-17，用户决定）**：接管数据集与基础数据集按记录逐项对照：帧率、状态/动作定义、相机角色、腕部图像变换、手部坐标域、关节顺序。**接管数据集一侧照旧严格**：没有记录（unverified）或与来源契约不符（mismatch）都拒绝。**基础数据集是正常数据，对它永久豁免**：没有记录、各行不一致、或与接管数据集不同，都只报告为 `exempt` 并写明"用户 2026-12-17 的决定"，不拒绝——过去的和将来的正常数据一样。preflight 逐项打印 `PAIRING … = VERIFIED/EXEMPT`，有豁免时另打印一行 `PAIRING NOTE`。所以现有第一轮基础数据集（没有记录手部坐标域与关节顺序）可以直接与 DAgger 数据集混训，不需要补全记录。代价需要知道：基础数据集与接管数据集腕部方向不同、帧率不同这类真实不一致，现在也只会被报告而不会被拒绝。
- **当前默认混合权重**：`BIYI_DAGGER_REPEAT=1`、默认 shuffle、默认采样器、损失为全部有效监督元素的均值（每个元素权重 1），来源权重 1 : 1；没有来源过采样、没有 4× 权重、不强制每个 batch 含 DAgger。当前每个有效监督元素等权。在 32 个完整 clean 窗口与一个三步 PINCH 窗口的示例中，DAgger 有效监督元素约占 0.012%。固定输入的 CPU 替身模型实验测得其梯度投影占比约为 0.11%。该实验不能预测正式模型或真实训练中的梯度贡献。（示例：clean 元素 51,200、DAgger 元素 6，占比 0.01172%。）另两种归约只用于离线分析，见 `scripts/biyi/README_stage1.md`。
- **腕部相机方向（2026-12-17，用户决定）**：用户在实机确认腕部相机画面与训练用的腕部 RGB 方向不同。推理端采取"在策略输入边界把腕部帧转 180°"，现为真机 runner 的默认行为（`run_pi05_real.py` 的 `WRIST_INPUT_ROTATION_DEG = 180`；`--wrist-input-rotation-deg 0` 恢复原样）。代码处注释：推理中腕部相机视角方向与 HF 仓库内腕部相机数据方向相同。只作用于给策略看的帧：归档与导出照旧（归档原帧，导出时转 180°），所以 DAgger 录制出来的训练帧与策略当时看到的一致。主 checkout（`/data/projects/biyivla_pi05/openpi`）的推理脚本没有这个改动，补丁在第二轮交付的 `candidates/main_checkout_wrist_turn/`。
- **未经真机验证的内容**：以上边界全部只在模拟设备、回放和替身数据上检查过。G7 → 控制台 → 真机 runner 的时序与 30 Hz 节拍、真实相机帧龄与时钟、放宽后的模式来源在真机上的实际手感（操作者配置/选择的模式是否够用）、SG100 canonical 反馈映射、接管后从策略留下位置延续的手感、臂回初始位判定、急停与工位锁在这条路径上的行为、录制的实物 episode 过 RAW validator、腕部转 180° 后的真机表现，都没有整机验证过；推送前最后一轮新增的规则同样只在假设备与替身数据上验证：无默认模式的入口与页面选择、按回执结束与反馈故障的区分、仅回执结束的数据被正式链路排除、归档不等待 runner 的锁。替身测试不是硬件验收。
