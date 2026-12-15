# G7 离线验收

π0.5 隔离工作树 pi05-g7-web 基于 e0780be，AVP g7-offline 基于 966d0fd。前者包含未发布的配套仲裁依赖。两仓修改未推送、部署或连接实物。现用 checkout 和本机 data-engineering 源码未修改。

## 复测

在 π0.5 隔离工作树运行下面的 CPU 验收。测试自行创建本机临时 HTTP、私有 Unix IPC、独立 mock 进程和合成图像，不需要实际设备。

```bash
G7_OFFLINE_ROOT=/home/heymandex2025/g7-offline G7_DATA_ENGINEERING_ROOT=/home/heymandex2025/data-g7-offline G7_LEROBOT_PYTHON=/data/projects/biyivla_pi05/openpi/.venv/bin/python PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/heymandex2025/g7-offline:/home/heymandex2025/pi05-g7-web /data/projects/VisionProTeleop/.venv/bin/python -m pytest -q -rs -p no:cacheprovider scripts/biyi_web/dagger_test.py scripts/biyi_web/server_test.py scripts/biyi_real/runtime_test.py scripts/biyi_real/offline_dagger_test.py scripts/biyi_web/offline_pipeline_test.py
node --test scripts/biyi_web/frontend_test.cjs
```

AVP 配套回归命令包含 SDK ABI 编译探针，但不打开 SDK 设备连接。

```bash
G7_SDK_DIR=/home/heymandex2025/桌面/G7_sdk_1.2.8.7_linux_x86_64 /data/projects/VisionProTeleop/.venv/bin/python -m pytest -q -rs sg100_teleop/tests/test_g7_intervention.py sg100_teleop/tests/test_g7_hand_teleop.py sg100_teleop/tests/test_grasp_mode.py sg100_teleop/tests/test_vla_raw_recorder.py sg100_teleop/tests/test_arm_hand_resume.py sg100_teleop/tests/test_vla_curated_pipeline.py
```

## 闭环范围

单项集成测试 test_http_ipc_production_loop_modes_and_same_recording 串联真实 Web HTTP、私有 IPC、独立进程中的生产 _run_control_loop mock 和 AVP BoundedMediaWriter。页面按钮另由 Node DOM 模拟器调用并发送真实 HTTP，浏览器渲染未验收。

正常 Mode 5 接管自动准备 recorder 和相对锚点，不要求另按 C/A。推理循环里没有形态，策略留下的手部只在预设形态附近，所以接管首拍不再要求逐轴相等：偏差不超过 0.20 rad 时先经过一段与模式切换同路径、不记标签的收敛段，超过则拒绝接管。回位判定使用 0.10 rad 邻域，因为回位由策略自身完成。策略仍每步提供完整 17D，模式键没有机械臂操作权，手部由同一个模拟 backend.submit 发送。1=FREE、2=HAND、3=CLAW、5=PINCH、6=TWO_FINGER。4 按既有源码属于 SCRIPT 控制源，G7 在线纠正不适用，前后端均拒绝并说明。键盘仅在会话持有者启用操作权且焦点处于控制面板时有效，输入框和可编辑区域不截获。

模式过渡复用已有 GraspModeController 和 JointCommandFilter。人工纠正同样经过默认参数的 JointCommandFilter：共享 ClosureSignalConditioner 的闩锁在松手时一步释放，过滤后成为与 AVP 线相同的 4 rad/s 斜坡，记录的是生效命令。Mode 6 固定 index_j1 的 π/2 预设在离线适配内受既有 canonical 1.57 上限约束，没有放宽边界。反馈和目标均确认后才记录 mode_event，包含请求/生效单调时间和 generation。过渡、固定预设与收尾没有专家标签，模式切换不自动停录。回位由模拟策略自身预定轨迹产生，任务完成后等待初始位置，按 2 并确认实际 HAND 生效，最后手动结束同一条录制。结束录制不恢复旧策略手部块。

缺/过期 G7、断连、失去 Web 心跳和录制失败拒绝启用或锁存故障。普通停止、急停与结束录制分开。默认实物控制台拒绝 DAgger 启用；显式模拟控制台拒绝真实相机、模型、设备和旧整机交权流程启动。

## 数据干跑

首条已接受的人工纠正才保存观察、实际动作和 RGB。行内同时保留 canonical 的 observation 与手部目标；action 的手部 11 维是检查点 backend 实际接收的 SG100 SDK-user 弧度，由 SG100HardwareMap 在边界转换一次（index_j1、middle_j1、little_j1 取反），policy_state 记录策略当拍实际看到的状态，导出前逐行核对二者关系。臂时间戳来自 backend 的 ArmCommandSent（限幅后命令与发送时间），按 command_bundle_id=控制拍号写入 arm_commands.jsonl；导出时每拍取首次发送，与发布时刻相差 0–100 ms 才算有效，缺失或迟到的拍记为无效臂命令，没有发送报告的 backend 回退为标注 publish_proxy 的发布时刻。测试将同一录制的观察、实际发送命令、相机帧和时间戳通过现有 RAW atomic writer、RAW validator（v4，robot_qcmd_hand_domain=sdk_user_rad）和 build_curated_episode 运行，统一时间戳取手、臂两个命令分量之后。设备说明与校准字段来自明确的合成测试 scaffold，不能作为实物验据。

hand_only_v1 显式保存 bool[N,17] expert_action_mask 和 mode generation。RAW→curated 拒绝缺掩码、臂标签和未声明契约的掩码。模式/来源边界及无人工纠正段不进入训练窗口，策略臂命令保留作为记录，臂掩码恒 false。旧数据来源仍为 unknown，不猜测来源，不强制旧数据使用新契约。

合成 RAW 标记 SYNTHETIC_TEST_ONLY、hardware_execution=false、training_ready=false。curated 保留 simulation=true、来源与掩码，并添加 MASK_AWARE_TRAINING_LOADER_NOT_CONNECTED 阻塞。training_manifest 对新契约不给可训练窗口。

## 发布门槛

本机 data-g7-offline（独立于现用 data-engineering 3881cc8）现已支持严格的 hand_only_v1 schema。联合验收设置 G7_DATA_ENGINEERING_ROOT=/home/heymandex2025/data-g7-offline 和 G7_LEROBOT_PYTHON=/data/projects/biyivla_pi05/openpi/.venv/bin/python 后，使用原 capture manifest 明确核对 G7 来源，保存 dagger/online_takeover/glove provenance，并生成官方 LeRobot v2.1 可读的独立检查产物。

检查产物使用 recorded_action 特征和逐步掩码 sidecar，没有标准 action 标签列。默认旧 loader 与发布 validator 拒绝该产物，合成标记、training_ready=false 和 publication_allowed=false 保留。模式段对应最终 episode 索引，窗口不跨 generation，读取器核对源哈希与逐步掩码。标准 clean_demo 行结构未改变。正式 mask-aware 训练 loader/loss 仍未接入，不能把检查产物当作训练可用数据。

生产 runner 的手部域为 SDK-user，G7 会话为 canonical；离线循环只在检查点边界用 SG100HardwareMap 转换一次，实物上的这一映射仍未验证。本原型只允许四个 offline_simulation 设备注入实际循环，没有 live CLI 开关。真实 G7 校准稳定性、SG100 canonical 反馈、延迟、碰撞与设备安全联锁均未验收。必须先固定两仓版本化输入/数采/仲裁协议并联合验证，再另行获准进行真机现场验收。当前不得单独发布 π0.5 仲裁依赖至 main。

## G7 捏合信号（离线设计，未接入任何入口）

AVP 的 CLAW/PINCH closure 取自食指 MCP 弯曲角，需要食指掌骨点；G7 没有掌骨传感器，g7_joints_to_hand 沿手掌轴猜测掌骨。在实录 /data/g7_takes/take_01 上这条线路 closure 最高 0.70，闩锁从未触发。g7-offline 的 sg100_teleop/tracking/g7_pinch_closure.py 改用拇指尖–食指尖距离：经过与每个 AVP 特征相同的 UnidirectionalCalibration 归一（neutral→0、active→1、截断），下游 ClosureSignalConditioner 与 GraspModeController 不变，因此记录值只是 closure 的函数，仍落在预设保证的范围和 task-1 训练集的手部数值范围内。按余弦定理，该距离与食指指节处两指尖的夹角近似成正比，五轮捏合内两种归一相差不超过 0.06（rms 0.02–0.03）。同一实录的结果：张开 0.000，捏紧保持 1.000（index_j2 84.59°、thumb_j2 −30°），没有逆向跟随。ApertureClosureController 可替换 DirectHandController 交给 OfflineIntervention；neutral/active 需按人标定（take_01 为 113.19 mm / 8.59 mm），CLAW 及其他模式未验证。离线检查脚本是树外的 /data/projects/g7_dagger_scratch/g7_pinch_closure_check.py。
