"use strict";

const $ = (id) => document.getElementById(id);
const pending = new Set();
let checkpoints = [];
let selectedFamily = "pi05";
let modelSpecs = [];
let catalogFamily = null;
let checkpointRequest = 0;
let checkpointsLoading = false;
const checkpointChoices = { pi05: "", g05: "" };
let mode = "standard";
let state = null;
let token = "";
let daggerOwner = null;
let daggerSequence = 0;
let daggerKeyboard = false;
// The takeover recording under review: which frame is shown, whether it plays, and the discard
// button's second-click window. The block only exists while a recording waits for its operator.
let reviewFrame = 0;
let reviewPlaying = false;
let reviewTimer = null;
let reviewToken = null;
let discardArmed = 0;
const reviewSrc = { head: null, wrist: null };
let cursor = 0;
let displayedLogs = 0;
let online = false;
let adoptedModelPid = null;
let result = null;
let drawnResult = null;
let toastTimer;
const retryAt = { head: 0, wrist: 0 };
const statusNames = {
  stopped: "未启动", starting: "启动中", running: "运行中", stopping: "正在停止",
  error: "出现错误", awaiting_enable: "等待开始", enabling: "正在使能", emergency_stopping: "紧急停止中",
};

async function api(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
  return data;
}

function toast(message, error = false) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").classList.toggle("error", error);
  $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, error ? 8500 : 4200);
}

async function mutate(buttonId, path, payload = {}, success = "操作已提交") {
  if (pending.has(buttonId)) return;
  pending.add(buttonId);
  render();
  try {
    await api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Control-Token": token },
      body: JSON.stringify({ model_family: selectedFamily, ...payload }),
    });
    toast(success);
    await refreshState();
  } catch (error) {
    toast(error.message, true);
  } finally {
    pending.delete(buttonId);
    render();
  }
}

function familySpec() {
  return modelSpecs.find((item) => item.id === selectedFamily) || {
    id: selectedFamily, environment_ready: selectedFamily === "pi05",
    checkpoint_root: selectedFamily === "pi05" ? state?.settings.checkpoint_root : "/home/khan/TestVLA/checkpoint",
    default_action_horizon: selectedFamily === "pi05" ? 50 : 32,
    model_action_dim: selectedFamily === "pi05" ? 32 : 27,
  };
}

function selectedCheckpoint() {
  return catalogFamily === selectedFamily ? checkpoints.find((entry) => entry.id === $("checkpoint").value) : null;
}

function actionHorizon() {
  if (active(state?.model)) return state.model.config.action_horizon || 50;
  return selectedCheckpoint()?.action_horizon || familySpec().default_action_horizon;
}

function renderMode() {
  for (const key of ["standard", "rtc"]) {
    const selected = key === mode;
    $(`mode-${key}`).classList.toggle("selected", selected);
    $(`mode-${key}`).setAttribute("aria-pressed", String(selected));
  }
  $("rtc-options").hidden = mode !== "rtc" || selectedFamily !== "pi05";
  $("mode-description").textContent = selectedFamily === "g05"
    ? (mode === "rtc" ? "g05 逐次重算，执行窗口固定为 1；不使用 pi05 的前缀引导。" : "使用 TestVLA 的 g05 模型、MEM 历史与本任务的归一化统计。")
    : mode === "rtc"
    ? "运行 infer_pi05_rtc.py，真机执行时使用前缀引导与异步对齐。"
    : "运行 infer_pi05.py，使用标准动作块推理。";
  $("rtc-note").textContent = selectedFamily === "g05"
    ? "g05 RTC 按原生逐次重算方式运行；真机执行窗口为 1，不传入 pi05 action_prefix。"
    : "pi05 RTC 单次测试没有历史动作前缀；真机执行时由原客户端自动传递 tail 并对齐延迟。";
}

function setMode(value) {
  mode = value;
  if (selectedFamily === "g05" && mode === "rtc") $("horizon").value = 1;
  else if ($("horizon").value === "1") $("horizon").value = 8;
  renderMode();
  render();
}

async function changeFamily(value) {
  if (!["pi05", "g05"].includes(value)) return;
  if (active(state?.model) || active(state?.robot) || state?.inference.state === "running" || pending.has("model-start")) {
    $("model-family").value = selectedFamily;
    toast("请先停止真机和模型，再切换模型。", true);
    return;
  }
  checkpointChoices[selectedFamily] = $("checkpoint").value;
  selectedFamily = value;
  $("model-family").value = value;
  checkpoints = [];
  catalogFamily = null;
  result = null;
  drawnResult = null;
  $("checkpoint").replaceChildren(new Option("正在扫描此模型的目录…", ""));
  $("num-steps").value = value === "g05" ? 4 : 10;
  setMode("standard");
  saveForm();
  await refreshCheckpoints();
}

function renderCheckpoint() {
  const item = selectedCheckpoint();
  $("checkpoint-name").textContent = item ? item.name : "等待选择权重";
  $("checkpoint-meta").textContent = item
    ? (!item.ready || item.compatible === false ? item.reason : `${item.size_gb} GB · 权重与归一化统计就绪`)
    : "自动识别权重与归一化统计";
  $("checkpoint-valid").textContent = item?.ready && item.compatible !== false ? "✓" : "—";
  $("checkpoint-path").textContent = item?.path || familySpec().checkpoint_root || "checkpoints";
}

async function refreshCheckpoints() {
  const family = selectedFamily;
  const request = ++checkpointRequest;
  checkpointsLoading = true;
  $("refresh-checkpoints").disabled = true;
  render();
  try {
    const data = await api(`/api/checkpoints?model_family=${encodeURIComponent(family)}`);
    if (request !== checkpointRequest || family !== selectedFamily) return;
    if (data.model_family && data.model_family !== family) throw new Error("返回的 checkpoint 不属于所选模型");
    if (family === "g05" && !data.model_family) throw new Error("当前后端尚未支持模型切换，请重启控制台");
    const previous = $("checkpoint").value;
    checkpoints = data.checkpoints;
    catalogFamily = family;
    $("checkpoint").replaceChildren();
    for (const item of checkpoints) {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = `${item.id}${!item.ready ? " · 不完整" : item.compatible === false ? " · 非本机任务" : ""}`;
      option.disabled = !item.ready;
      $("checkpoint").append(option);
    }
    if (!checkpoints.length) {
      const option = new Option(family === "g05" ? "未发现 g05 .pt/.pth checkpoint" : "未发现 model.safetensors", "");
      $("checkpoint").append(option);
    }
    const preferred = active(state?.model) && (state.model.config.model_family || "pi05") === family
      ? state.model.config.checkpoint : checkpointChoices[family] || previous;
    const chosen = checkpoints.find((item) => item.id === preferred && item.ready)
      || checkpoints.find((item) => family === "pi05" && item.id.includes("step-9747") && item.ready)
      || checkpoints.find((item) => item.ready && item.compatible !== false)
      || checkpoints.find((item) => item.ready);
    $("checkpoint").value = chosen?.id || "";
    checkpointChoices[family] = chosen?.id || "";
    $("checkpoint-count").textContent = `${checkpoints.length} 个 · ${checkpoints.filter((item) => item.ready && item.compatible !== false).length} 个匹配`;
    renderCheckpoint();
    render();
  } catch (error) {
    if (request !== checkpointRequest || family !== selectedFamily) return;
    checkpoints = [];
    catalogFamily = null;
    $("checkpoint").replaceChildren(new Option("扫描失败，请刷新", ""));
    $("checkpoint-count").textContent = "扫描失败";
    toast(`扫描 checkpoint 失败：${error.message}`, true);
  } finally {
    if (request === checkpointRequest) {
      checkpointsLoading = false;
      $("refresh-checkpoints").disabled = false;
      render();
    }
  }
}

async function scanDevices(notify = true) {
  $("scan-devices").disabled = true;
  try {
    const data = await api("/api/devices");
    for (const [key, model] of [["head", "D455"], ["wrist", "D405"]]) {
      $(`${key}-devices`).replaceChildren();
      const matches = data.devices.filter((device) => device.name.endsWith(model));
      for (const device of matches) {
        const option = document.createElement("option");
        option.value = device.serial;
        option.label = device.name;
        $(`${key}-devices`).append(option);
      }
      if (!$(`${key}-serial`).value && matches.length === 1) $(`${key}-serial`).value = matches[0].serial;
    }
    if (notify) toast(data.devices.length ? `检测到 ${data.devices.length} 台 RealSense 设备` : "未检测到 RealSense 设备，可连接后重新检测");
  } catch (error) {
    if (notify) toast(`相机检测失败：${error.message}`, true);
  } finally {
    render();
  }
}

function active(process) {
  return Boolean(process?.pid);
}

function badge(id, value, label) {
  const element = $(id);
  element.className = "tag";
  if (["running", "awaiting_enable"].includes(value)) element.classList.add("good");
  else if (["starting", "stopping", "enabling"].includes(value)) element.classList.add("warm");
  else if (value === "error") element.classList.add("bad");
  else if (value === "emergency_stopping") element.classList.add("bad");
  element.textContent = label || ({
    running: "ONLINE", stopped: "IDLE", starting: "LOADING", stopping: "STOPPING",
    awaiting_enable: "READY", enabling: "ARMING", error: "ERROR", emergency_stopping: "STOPPING",
  })[value] || "IDLE";
}

function disable(id, condition) {
  $(id).disabled = !online || Boolean(condition) || pending.has(id);
}

function render() {
  const dg = state?.dagger;
  const dgActive = online && dg?.available && dg?.state === "running";
  $("dagger-start").disabled = !dgActive || !dg.can_start || pending.has("dagger-start");
  $("dagger-done").disabled = !dgActive || !daggerOwner || dg.phase !== "correcting";
  $("dagger-focus").disabled = !dgActive || !daggerOwner;
  $("dagger-focus").textContent = daggerKeyboard ? "停用手型数字键" : "启用手型数字键";
  $("dagger-finish").disabled = !dgActive || !daggerOwner || !dg.can_finish || pending.has("dagger-start");
  const number = (value, digits = 2) => (value == null || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits));
  // The takeover's starting mode, where it comes from and whether a trusted reading stands behind it.
  const grasp = dg?.grasp_mode;
  const graspText = !grasp ? ""
    : grasp.policy ? `接管起始模式 ${grasp.policy}（${grasp.trusted ? "可信读数" : "操作者配置，未经可信读数确认"}）。`
    : `接管起始模式：未配置，接管不会开始（${grasp.reason}）。`;
  const review = dg?.available ? dg.review : null;
  $("dagger-status").textContent = daggerStatus(dg, review, graspText);
  renderReview(dg, review);
  // Once the takeover has ended the digit keys are disarmed again: a key sent afterwards would
  // only buy a misleading "正在切换手型" reply from the runner.
  if (dg?.available && (dg.phase === "finished" || dg.phase === "idle")) {
    daggerKeyboard = false;
    $("dagger-focus").textContent = "启用手型数字键";
  }
  // The save location, shown while a takeover runner exists; the review block names which episode
  // number the next keep takes there.
  $("dagger-data-dir").hidden = !(online && dg?.available && dg.data_dir);
  $("dagger-data-dir-label").textContent = dg?.data_dir ? `DAgger 数据保存位置：${dg.data_dir}` : "";
  $("dagger-data-dir-warning").textContent = dg?.data_dir_warning || "";
  $("dagger-copy-path").hidden = !(dg?.available && review?.decision === "kept" && review.raw_episode);

  if (!state) return;
  const model = state.model;
  const robot = state.robot;
  const emergency = robot.emergency || {};
  const cameras = state.cameras;
  const modelActive = active(model);
  const robotActive = active(robot);
  const cameraActive = ["starting", "running"].includes(cameras.state);
  const fresh = ["head", "wrist"].every((key) => cameras.streams[key]?.fresh);
  const cameraCount = ["head", "wrist"].filter((key) => cameras.streams[key]?.fresh).length;
  const modelReady = model.state === "running" && modelActive;
  const inferenceBusy = state.inference.state === "running";
  const prompt = $("prompt").value.trim();
  const hasPrompt = prompt.length > 0 && prompt.length <= 4000;
  const spec = familySpec();
  const checkpoint = selectedCheckpoint();
  const horizon = actionHorizon();
  const compatible = Boolean(checkpoint?.ready) && checkpoint.compatible !== false;
  const canLoad = compatible && spec.environment_ready !== false;

  if (modelActive && model.pid !== adoptedModelPid) {
    const config = model.config;
    adoptedModelPid = model.pid;
    if (checkpoints.some((entry) => entry.id === config.checkpoint)) $("checkpoint").value = config.checkpoint;
    $("device").value = config.device;
    $("num-steps").value = config.num_steps;
    $("seed").value = config.seed;
    if (config.schedule) $("schedule").value = config.schedule;
    if (config.guidance_weight !== undefined) $("guidance-weight").value = config.guidance_weight;
    mode = config.mode;
    renderMode();
    renderCheckpoint();
  }
  if (!modelActive) adoptedModelPid = null;
  $("model-status").textContent = model.state === "stopped" ? "未加载" : statusNames[model.state];
  $("camera-status").textContent = `${cameraCount} / 2`;
  const shownMode = modelActive ? model.config.mode : mode;
  $("mode-status").textContent = shownMode === "rtc" ? "RTC 推理" : "标准推理";
  $("robot-status").textContent = robot.state === "stopped" ? "未连接" : statusNames[robot.state];
  badge("model-badge", model.state);
  badge("robot-badge", robot.state);
  $("runtime-device").textContent = modelActive ? model.config.device.toUpperCase() : "本机运行";
  $("runtime-address").textContent = window.location.host;
  $("policy-endpoint").textContent = `127.0.0.1:${state.settings.policy_port}`;
  $("family-version").textContent = selectedFamily === "pi05" ? "π0.5" : "G0.5";
  $("action-shape").textContent = `${horizon} × 17`;
  $("action-size-label").textContent = `action ${horizon} × 17`;
  $("observation-size-label").textContent = selectedFamily === "pi05" ? "RGB 224²" : "RGB 640 × 480";
  $("model-config-label").textContent = selectedFamily === "pi05" ? "pi05_biyi_stage1" : "rm65_sg100";
  $("model-dim-label").textContent = `${spec.model_action_dim}D → 17D`;
  $("model-family-message").textContent = spec.environment_ready === false
    ? `${selectedFamily} 环境尚未配置。启动控制台时通过 --${selectedFamily === "g05" ? "g05" : "policy"}-python 指定对应的 Python 环境。`
    : `Checkpoint 目录：${spec.checkpoint_root}`;
  $("horizon").max = Math.max(1, horizon - 1);
  if (Number($("horizon").value) >= horizon) $("horizon").value = Math.min(8, horizon - 1);
  if (selectedFamily === "g05" && mode === "rtc") $("horizon").value = 1;

  disable("model-family", modelActive || robotActive || inferenceBusy || pending.has("model-start"));
  for (const id of ["checkpoint", "mode-standard", "mode-rtc", "device", "num-steps", "seed", "schedule", "guidance-weight"]) disable(id, modelActive || robotActive || pending.has("model-start") || (id === "checkpoint" && checkpointsLoading));
  disable("model-start", modelActive || robotActive || inferenceBusy || checkpointsLoading || !canLoad);
  disable("model-stop", !modelActive || robotActive || inferenceBusy || model.state === "stopping");
  $("model-start").lastChild.textContent = model.state === "starting" ? " 正在加载 checkpoint…" : " 加载并启动模型";
  $("model-message").classList.toggle("error", model.state === "error");
  $("model-message").textContent = model.error || ({
    starting: "模型正在加载，可能需要数分钟。可在运行日志中查看进度。",
    running: `${(model.config.model_family || "pi05").toUpperCase()} 已就绪 · PID ${model.pid} · ${model.config.mode === "rtc" ? "RTC" : "Standard"}`,
    stopping: "正在停止推理服务并释放显存…",
    stopped: !compatible && checkpoint?.reason ? checkpoint.reason : spec.environment_ready === false
      ? `缺少 ${selectedFamily} 环境：${spec.policy_python || "请指定 --g05-python"}`
      : "选择此模型的 checkpoint 后即可加载。首次加载需要等待，请在日志中查看进度。",
  })[model.state] || "请查看日志。";

  for (const key of ["head", "wrist"]) {
    const metric = cameras.streams[key];
    const image = $(`${key}-stream`);
    const show = online && cameras.state === "running" && Boolean(metric?.fresh);
    $(`${key}-empty`).hidden = show;
    image.hidden = !show;
    $(`${key}-live`).hidden = !show;
    $(`${key}-fps`).textContent = metric?.fresh ? metric.fps.toFixed(1) : "—";
    $(`${key}-age`).textContent = metric ? `${metric.age_ms} ms` : "— ms";
    $(`${key}-serial-label`).textContent = cameras.serials[key] || "设备未连接";
    if (show && !image.hasAttribute("src") && Date.now() >= retryAt[key]) image.src = `/stream/${key}.mjpg?v=${Date.now()}`;
    if (!show && image.hasAttribute("src")) image.removeAttribute("src");
    if (cameraActive && cameras.serials[key]) $(`${key}-serial`).value = cameras.serials[key];
    disable(`${key}-serial`, cameraActive || robotActive);
  }
  disable("scan-devices", cameraActive || robotActive);
  disable("camera-start", cameraActive || robotActive || !$("head-serial").value.trim() || !$("wrist-serial").value.trim());
  disable("camera-stop", !cameraActive || robotActive || inferenceBusy);
  $("camera-message").textContent = cameras.error || (cameras.state === "starting" ? "正在打开两路 RealSense 相机…" : cameras.state === "running" && !fresh ? "相机图像已超时，请检查设备或日志。" : "相机图像由预览与推理共用。");

  for (const id of ["prompt", "arm-ip", "arm-port", "hand-port", "horizon", "max-steps"]) disable(id, robotActive);
  disable("hand-hold", robotActive || pending.has("robot-prepare") || selectedFamily === "g05");
  $("hold-status").textContent = selectedFamily === "g05" ? "G0.5 不应用 Grasp hold"
    : robotActive ? `本次运行 Grasp hold：${robot.config?.hand_hold === true ? "开启" : robot.config?.hand_hold === false ? "关闭" : "未知"}` : "启动前可选择";
  disable("horizon", robotActive || (selectedFamily === "g05" && mode === "rtc"));
  const prepareReasons = [];
  if (!online) prepareReasons.push("请等待控制台恢复连接");
  if (!modelReady) prepareReasons.push(model.state === "starting" ? "请等待模型加载完成" : "请先加载并启动模型");
  if (!fresh) {
    if (!cameraActive) prepareReasons.push("请先连接两路相机");
    else if (cameras.state === "starting") prepareReasons.push("请等待两路相机连接完成");
    else prepareReasons.push(`请检查${["head", "wrist"].filter((key) => !cameras.streams[key]?.fresh).map((key) => key === "head" ? "头部" : "腕部").join("、")}相机，画面尚未就绪或已超时`);
  }
  if (inferenceBusy) prepareReasons.push("请等待单次推理完成");
  if (!hasPrompt) prepareReasons.push(prompt ? "任务指令不能超过 4000 字符" : "请先填写上方的任务指令（灰色示例不是已填写内容）");
  if (pending.has("robot-prepare")) prepareReasons.push("正在提交真机连接请求");
  const prepareMessage = prepareReasons.length ? `尚不能连接：${prepareReasons.join("；")}。` : "模型、两路相机和任务指令已就绪，可以连接并进入初始位姿。";
  $("robot-prepare-message").textContent = prepareMessage;
  $("robot-prepare-message").hidden = robotActive;
  $("robot-prepare").title = robotActive ? "真机客户端已启动" : prepareMessage;
  disable("robot-prepare", robotActive || prepareReasons.length > 0);
  const robotStopping = ["stopping", "emergency_stopping"].includes(robot.state);
  const stopPending = pending.has("robot-stop") || pending.has("robot-emergency-stop");
  disable("robot-enable", robot.state !== "awaiting_enable" || !modelReady || !fresh || stopPending);
  const handingOff = state.handoff && state.handoff !== "idle";
  disable("robot-handoff", handingOff || !["running", "awaiting_enable"].includes(robot.state));
  $("handoff-status").textContent = handingOff ? "交权已锁定，待核实设备释放及停稳" : "";
  if (handingOff) for (const id of ["model-start", "camera-start", "robot-prepare", "robot-enable"]) disable(id, true);
  disable("robot-stop", !robotActive || robotStopping || stopPending);
  disable("robot-emergency-stop", !robotActive || robotStopping || stopPending);
  if (state?.dagger?.available && state.dagger.simulation !== false) {
    // A simulation console stops its runner only; the live one keeps the real robot buttons.
    $("robot-stop").disabled = !online || stopPending || state.dagger.state !== "running";
    $("robot-emergency-stop").disabled = !online || stopPending || state.dagger.state === "estopped";
  }

  $("robot-stop").lastChild.textContent = robot.state === "stopping" || pending.has("robot-stop") ? " 正在停止…" : " 停止执行";
  disable("infer-once", handingOff || !modelReady || !fresh || robotActive || inferenceBusy || !hasPrompt);
  disable("state17", robotActive || inferenceBusy);

  const descriptions = {
    stopped: ["准备开始一次推理", "加载模型、连接相机并填写指令后，可连接真机。"],
    starting: ["正在连接设备并进入初始位姿", "客户端正在连接 RM65 / SG100、完成初始位姿与 anchor，并获取第一块动作。"],
    awaiting_enable: ["设备已准备完成", "首块动作已就绪。点击“开始执行”后，客户端将使能并以 30 Hz 提交动作。"],
    enabling: ["正在使能真机", "正在执行原客户端的 A-enable 顺序，请观察日志。"],
    running: ["真机正在执行任务", selectedFamily === "g05"
      ? `g05 动作块 ${horizon} × 17，${mode === "rtc" ? "逐次重算、执行窗口为 1" : "在后台异步推理"}。预览持续更新。`
      : "预览持续更新。动作块在后台异步请求，RTC 模式自动传递前缀并对齐延迟。"],
    stopping: ["正在通过 Ctrl-C 停止真机", "已请求客户端按原有流程退出并释放设备。相机预览和模型服务继续保留。"],
    emergency_stopping: ["正在执行紧急停止", ({
      requested: "请求已发送，正在撤销手部和机械臂控制权限。",
      disarmed: "D 禁用操作已完成，正在保存停止时刻的关节角 JSON。",
      saved: "关节角 JSON 已保存，正在执行 Ctrl-C 并释放设备。",
      failed: emergency.error || "快照保存出现错误，客户端仍会执行 Ctrl-C 退出，请查看日志。",
    })[emergency.phase] || "正在执行 D 禁用、保存快照和 Ctrl-C 退出。"],
    error: ["真机客户端已退出", robot.error || "请查看运行日志，处理设备或推理错误后重新连接。"],
  };
  const [title, description] = robot.state === "stopped" && emergency.phase === "complete"
    ? ["紧急停止已完成", "D 禁用与 JSON 保存已完成，真机客户端已通过 Ctrl-C 退出。"]
    : descriptions[robot.state] || descriptions.stopped;
  $("robot-progress-title").textContent = title;
  $("robot-progress-description").textContent = description;
  $("robot-progress").className = `robot-progress ${robot.state === "awaiting_enable" ? "ready" : robot.state}`;
  $("emergency-snapshot-panel").hidden = !emergency.snapshot;
  $("emergency-snapshot-path").textContent = emergency.snapshot || "";
  $("emergency-snapshot-message").textContent = emergency.error
    ? `快照包含异常或不可用反馈：${emergency.error}。请查看 JSON 中的 sources、feedback 与 errors。`
    : "单位 rad；包含臂 6 维、手 11 维、state17、采样时间与反馈来源。";
  $("emergency-snapshot-panel").classList.toggle("snapshot-warning", Boolean(emergency.error));
  const inference = state.inference.result && (state.inference.result.model_family || "pi05") !== selectedFamily
    ? { state: "idle", result: null, error: null } : state.inference;
  $("inference-status").textContent = ({ idle: `输出 ${horizon} × 17 维动作`, running: "正在推理…", error: inference.error, done: `${inference.result?.latency_ms} ms · ${inference.result?.actions.length} × 17` })[inference.state] || "";
  result = inference.result;
  $("result-panel").hidden = !result;
  if (result && result.actions !== drawnResult) {
    drawnResult = result.actions;
    $("action-preview").textContent = `首行动作 [17]：\n${result.actions[0].map((value) => value.toFixed(5)).join(", ")}\n相机帧：HEAD #${result.frame_numbers.head} · WRIST #${result.frame_numbers.wrist}`;
    $("chart-range").textContent = `${result.actions.length} steps · rad`;
    requestAnimationFrame(drawChart);
  }
}

function drawChart() {
  if (!result || !$("robot").querySelector("details").open) return;
  const canvas = $("action-chart");
  const bounds = canvas.getBoundingClientRect();
  if (!bounds.width) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = bounds.width * dpr;
  canvas.height = bounds.height * dpr;
  const context = canvas.getContext("2d");
  context.scale(dpr, dpr);
  const width = bounds.width;
  const height = bounds.height;
  const values = result.actions.flatMap((row) => row.slice(0, 6));
  let min = Math.min(...values);
  let max = Math.max(...values);
  const pad = Math.max((max - min) * .12, .01);
  min -= pad;
  max += pad;
  const left = 43, top = 14, right = 14, bottom = 22;
  context.font = "10px monospace";
  for (let tick = 0; tick <= 3; tick++) {
    const y = top + tick * (height - top - bottom) / 3;
    context.strokeStyle = "#233142";
    context.beginPath(); context.moveTo(left, y); context.lineTo(width - right, y); context.stroke();
    context.fillStyle = "#627d96";
    context.fillText((max - tick * (max - min) / 3).toFixed(2), 5, y + 3);
  }
  context.fillText("0", left, height - 6);
  const lastStep = Math.max(1, result.actions.length - 1);
  context.fillText(String(lastStep), width - right - 13, height - 6);
  const colors = ["#65e0c1", "#8aaeff", "#d2a0f0", "#f5c57d", "#ef9ca7", "#8bc9e1"];
  for (let joint = 0; joint < 6; joint++) {
    context.strokeStyle = colors[joint]; context.lineWidth = 1.5; context.beginPath();
    result.actions.forEach((row, step) => {
      const x = left + step / lastStep * (width - left - right);
      const y = top + (max - row[joint]) / (max - min) * (height - top - bottom);
      if (step === 0) context.moveTo(x, y); else context.lineTo(x, y);
    });
    context.stroke();
  }
}

function connection(ok, error = "") {
  online = ok;
  $("connection-indicator").className = `connection ${ok ? "online" : "offline"}`;
  $("connection-indicator").replaceChildren();
  const dot = document.createElement("span"); dot.className = "dot";
  $("connection-indicator").append(dot, document.createTextNode(ok ? "控制台已连接" : "控制台连接中断"));
  $("connection-banner").hidden = ok;
  $("connection-banner").textContent = ok ? "" : `本机控制台连接中断：${error}。请检查后端进程；页面会自动重连。`;
}

async function refreshState() {
  try {
    state = await api("/api/state");
    modelSpecs = state.models || modelSpecs;
    const dgNow = state.dagger;
    if (dgNow?.available && dgNow.owner && daggerOwner !== dgNow.owner) {
      // After a page refresh the runner's owner and sequence come back with the snapshot, so
      // "任务完成" / "手动结束" and the number keys keep working.
      daggerOwner = dgNow.owner;
      daggerSequence = dgNow.sequence ?? 0;
      daggerKeyboard = daggerKeyboard || (dgNow.phase !== "finished" && dgNow.phase !== "idle");
    }
    const runningFamily = state.model.config.model_family || "pi05";
    if (active(state.model) && runningFamily !== selectedFamily) {
      checkpointChoices[selectedFamily] = $("checkpoint").value;
      selectedFamily = runningFamily;
      $("model-family").value = selectedFamily;
      catalogFamily = null;
      checkpoints = [];
      adoptedModelPid = null;
      await refreshCheckpoints();
    }
    token = state.control_token;
    connection(true);
    render();
  } catch (error) {
    connection(false, error.message);
    render();
  }
}

async function refreshLogs() {
  const data = await api(`/api/logs?after=${cursor}`);
  if (!data.logs.length) return;
  $("log-output").querySelector(".log-placeholder")?.remove();
  const fragment = document.createDocumentFragment();
  for (const entry of data.logs) {
    cursor = Math.max(cursor, entry.id);
    const line = document.createElement("div"); line.className = "log-line";
    const time = document.createElement("span"); time.className = "log-time";
    time.textContent = new Date(entry.time).toLocaleTimeString("zh-CN", { hour12: false, timeZone: "Asia/Shanghai" });
    const source = document.createElement("span"); source.className = `log-source ${entry.source}`; source.textContent = `[${entry.source}]`;
    const message = document.createElement("span"); message.className = "log-message"; message.textContent = entry.message;
    line.append(time, source, message); fragment.append(line);
  }
  $("log-output").append(fragment);
  while ($("log-output").childElementCount > 500) $("log-output").firstElementChild.remove();
  displayedLogs = $("log-output").childElementCount;
  $("log-count").textContent = `${displayedLogs} 条`;
  if ($("autoscroll").checked) $("log-output").scrollTop = $("log-output").scrollHeight;
}

function saveForm() {
  try {
    const values = {};
    for (const id of ["model-family", "head-serial", "wrist-serial", "arm-ip", "arm-port", "hand-port", "horizon", "max-steps", "prompt"]) values[id] = $(id).value;
    localStorage.setItem("biyivla.console.form.v1", JSON.stringify(values));
  } catch (_) { /* Browser storage may be disabled. */ }
}

$("model-family").addEventListener("change", () => changeFamily($("model-family").value));
$("checkpoint").addEventListener("change", () => { checkpointChoices[selectedFamily] = $("checkpoint").value; renderCheckpoint(); render(); });
$("refresh-checkpoints").addEventListener("click", refreshCheckpoints);
$("scan-devices").addEventListener("click", () => scanDevices());
for (const value of ["standard", "rtc"]) $(`mode-${value}`).addEventListener("click", () => setMode(value));
for (const id of ["head-serial", "wrist-serial", "prompt", "arm-ip", "arm-port", "hand-port", "horizon", "max-steps"]) $(id).addEventListener("input", () => { saveForm(); render(); });

$("model-start").addEventListener("click", () => mutate("model-start", "/api/model/start", {
  checkpoint: $("checkpoint").value, mode, device: $("device").value,
  num_steps: Number($("num-steps").value), seed: Number($("seed").value),
  schedule: $("schedule").value, guidance_weight: Number($("guidance-weight").value),
}, "模型加载已开始，可在日志中查看进度"));
$("model-stop").addEventListener("click", () => mutate("model-stop", "/api/model/stop", {}, "正在停止模型服务"));
$("camera-start").addEventListener("click", () => mutate("camera-start", "/api/cameras/start", {
  head_serial: $("head-serial").value.trim(), wrist_serial: $("wrist-serial").value.trim(),
}, "正在连接相机"));
$("camera-stop").addEventListener("click", () => mutate("camera-stop", "/api/cameras/stop", {}, "相机已断开"));
$("robot-prepare").addEventListener("click", () => mutate("robot-prepare", "/api/robot/prepare", {
  prompt: $("prompt").value.trim(), arm_ip: $("arm-ip").value.trim(), arm_port: Number($("arm-port").value),
  hand_hold: selectedFamily === "pi05" && $("hand-hold").checked,
  hand_port: $("hand-port").value.trim(), open_loop_horizon: Number($("horizon").value), max_control_steps: Number($("max-steps").value),
  dagger_mode: $("dagger-mode").value || null,
}, "客户端已启动，将连接设备并进入初始位姿"));
$("robot-enable").addEventListener("click", () => mutate("robot-enable", "/api/robot/enable", {}, "已触发真机使能"));
$("robot-handoff").addEventListener("click", () => {
  if (window.confirm("停止发送并关闭推理入口？真机交接需要独立的停稳和释放验据。"))
    mutate("robot-handoff", "/api/robot/handoff", {}, "交权已开始");
});
function daggerErrorText(message) {
  const dg = state?.dagger;
  if (/policy has not returned to initial position/.test(message)) {
    const gap = dg?.home_gap_rad;
    const degrees = gap != null ? `（还差 ${(gap * 180 / Math.PI).toFixed(1)}°）` : "";
    return `机械臂还没回到初始位置${degrees}：回位后再按 2，或点“手动结束 DAgger 录制”`;
  }
  if (/mode transition or session is not ready/.test(message)) return "正在切换手型，等切换完成后再按";
  if (/previous command not applied/.test(message)) return "上一个按键还没处理完，请慢一点";
  if (/stale command|session ownership required|expired IPC command/.test(message)) {
    return "接管通道的状态已更新，请刷新页面后再试";
  }
  if (/runner safety latch is closed/.test(message)) return "接管已经结束或运行已停止";
  if (/takeover refused:/.test(message)) return `接管没有启动：${message.replace(/^.*?takeover refused:\s*/, "")}`;
  if (/camera writer failed|recording could not be written/.test(message)) return "录制出错，请查看客户端日志";
  return message;
}

async function daggerCommand(op, key, retried = false) {
  if (pending.has("dagger-start")) return;
  pending.add("dagger-start");
  render();
  try {
    const reply = await api(`/api/dagger/${op}`, {
      method: "POST", headers: {"Content-Type":"application/json", "X-Control-Token":token},
      body: JSON.stringify({owner:daggerOwner, sequence:daggerSequence+1, key}),
    });
    if (op === "start") { daggerOwner = reply.owner; daggerSequence = 0; }
    else daggerSequence += 1;
    await refreshState();
  } catch (error) {
    const text = String(error.message);
    if (op === "start" && !retried && /stale/.test(text)) {
      // The feedback had not settled when the request landed: one silent automatic retry after
      // 300 ms; only a second failure is shown to the operator.
      setTimeout(() => { daggerCommand("start", key, true); }, 300);
    } else {
      toast(daggerErrorText(text), true);
    }
  }
  finally { pending.delete("dagger-start"); render(); }
}
$("dagger-start").addEventListener("click", () => daggerCommand("start"));
$("dagger-done").addEventListener("click", () => daggerCommand("done"));
$("dagger-finish").addEventListener("click", () => daggerCommand("finish"));

// The review of a finished takeover's recording: both recorded camera streams side by side, the
// frame each recorded row shows, and the one decision the recording takes. The block is hidden
// until there is a recording to decide; nothing is fetched while it is hidden.
function daggerStatus(dg, review, graspText) {
  const number_ = (value, digits = 2) => (value == null || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits));
  if (!dg?.available) {
    if (dg?.review_orphan) {
      return `上次运行有一条未处理的接管录制（${dg.review_orphan.frames ?? "?"} 帧，未归档）。事后归档：${dg.review_orphan.command}`;
    }
    return dg?.error || "G7 手部接管未启用";
  }
  const glove = `手套闭合量 ${number_(dg.glove?.closure)}（指尖 ${number_(dg.glove?.aperture_mm, 1)} mm）· 手爪闭合量 ${number_(dg.hand_closure)}`;
  const modeKeys = "模式键 1 自由、2 HAND、3 CLAW、5 PINCH、6 双指。";
  const gap = dg.home_gap_rad != null ? `（还差 ${(dg.home_gap_rad * 180 / Math.PI).toFixed(1)}°）` : "";
  const prefix = dg.simulation === false ? "实物 · " : "离线模拟 · ";
  if (dg.phase === "finished") {
    if (review) {
      const outcome = review.decision === "kept"
        ? `已保留 · 已保存到 ${review.raw_episode || ""}`
        : review.decision === "discarded" ? `已丢弃 · ${dg.rows} 帧`
        : review.state === "finalizing" ? "录制已结束，正在准备审查…"
        : review.state === "archiving" ? "正在归档…"
        : review.state === "review" ? `等待审查 · ${dg.rows} 帧`
        : review.state === "keep_failed" ? `归档失败：${review.reason || "请查看日志"}`
        : "录制已结束，正在准备审查…";
      return `${dg.finish?.trigger === "manual" ? "手动" : "自动"}结束录制 · ${outcome}`;
    }
    // review 还没出来（finalize 尚未在 runner 侧完成）：同样停在“准备审查”。
    return dg.rows > 0
      ? `${prefix}录制已结束，正在准备审查…`
      : `${prefix}接管已结束：没有有效纠正，未产生录制。`;
  }
  if (dg.phase === "idle") {
    const refused = dg.simulation === false && dg.refused ? `上次接管被拒：${dg.refused}。` : "";
    return `${prefix}${refused}${glove} · 录制 ${dg.rows} 帧。按 A 接管，首次有效纠正开录；${modeKeys} 点“任务完成”→ 等臂回到初始位置 → 按 2（按的时候保持手静止约 1 秒）自动结束进入审查；任何时候可点“手动结束 DAgger 录制”。${graspText}`;
  }
  if (dg.phase === "waiting") return `${prefix}接管启动中…`;
  if (dg.phase === "armed") return `${prefix}已接管，还没有有效纠正；手产生动作后开始录制。${glove} · ${modeKeys}`;
  if (dg.phase === "correcting") {
    return `${prefix}纠正中 · 录制 ${dg.rows} 帧 · ${glove} · 点“任务完成”后等臂回到初始位置按 2 结束；也可点“手动结束 DAgger 录制”。`;
  }
  if (dg.phase === "returning") {
    return `${prefix}已点“任务完成”：等机械臂回到初始位置${gap}，回位后按 2 结束；也可点“手动结束 DAgger 录制”。`;
  }
  if (dg.phase === "mode_switching" || dg.phase === "switching") {
    return `${prefix}正在切换手型…（切换完成前数字键不受理）`;
  }
  if (dg.phase === "confirmed") return `${prefix}已切到手型，正在结束录制…`;
  return `${prefix}${dg.phase}`;
}

function renderReview(dg, review) {
  const shown = Boolean(online && dg?.available && dg.state === "running" && review && !review.decision);
  $("dagger-review").hidden = !shown;
  if (!shown) {
    stopReviewPlayback();
    for (const id of ["head", "wrist"]) {
      reviewSrc[id] = null;
      $(`review-${id}`).removeAttribute("src");
    }
    return;
  }
  if (reviewToken !== review.media_dir) {
    reviewToken = review.media_dir;
    reviewFrame = 0;
    setReviewPlaying(false);
    disarmDiscard();
    $("review-scrub").max = Math.max(0, (review.frames || 1) - 1);
    $("review-scrub").value = 0;
  }
  $("dagger-review-title").textContent = ({
    finalizing: "录制整理中…",
    review: "请回放审查这条录制，然后保留或丢弃",
    unkeepable: "这条录制不能保留",
    archiving: "正在归档…",
    keep_failed: "归档失败，可重试保留或改为丢弃",
  })[review.state] || review.state;
  const hz = review.hz || 30;
  $("review-facts").textContent = [
    review.instruction ? `指令「${review.instruction}」` : null,
    `${review.frames} 帧 · ${review.duration_s ?? "—"} 秒（${hz} Hz）`,
    `${review.end?.trigger === "manual" ? "手动" : "自动"}结束${review.end?.automatic_conditions_met ? "（满足自动结束条件）" : ""}`,
    `起始模式 ${review.mode?.value ?? "—"}${review.mode?.trusted ? "" : "（未经可信读数确认）"}`,
  ].filter(Boolean).join(" · ");
  $("review-note").textContent = review.reason ? `不能保留的原因：${review.reason}` : "";
  $("review-target").textContent = dg?.data_dir
    ? `保留后将保存到：${dg.data_dir}/raw/episode_${String(dg.data_dir_next_episode ?? 0).padStart(6, "0")}.npz`
    : "";
  disable("review-keep", !["review", "keep_failed"].includes(review.state));
  disable("review-discard", !["review", "unkeepable", "keep_failed"].includes(review.state));
  setReviewFrame(Math.min(reviewFrame, Math.max(0, (review.frames || 1) - 1)), review);
  if (reviewPlaying) startReviewTimer(hz); else stopReviewTimer();
}

function setReviewFrame(k, review = state?.dagger?.review) {
  const frames = Number(review?.frames || 0);
  if (!frames) return;
  reviewFrame = Math.min(Math.max(0, k), frames - 1);
  $("review-scrub").value = reviewFrame;
  $("review-time").textContent = `${reviewFrame + 1} / ${frames} · ${(reviewFrame / (review.hz || 30)).toFixed(2)} 秒`;
  // Which recorded frame the row shows is the row's own (the runner read it from the recording);
  // only a recording whose frames are not the plain sequence carries the mapping.
  const mapping = Array.isArray(review?.frame_index) ? review.frame_index : null;
  for (const [role, id] of [["head", "head"], ["right_wrist", "wrist"]]) {
    const index = mapping ? mapping[reviewFrame] : reviewFrame;
    const source = `/api/dagger/review/${role}/${String(index ?? reviewFrame).padStart(6, "0")}.jpg`;
    if (reviewSrc[id] !== source) {
      reviewSrc[id] = source;
      const image = $(`review-${id}`);
      image.src = source;
      image.hidden = false;
      $(`review-${id}-missing`).hidden = true;
    }
  }
}

function setReviewPlaying(playing) {
  reviewPlaying = playing;
  $("review-play").textContent = playing ? "暂停" : "播放";
}

function startReviewTimer(hz) {
  stopReviewTimer();
  reviewTimer = setInterval(() => {
    const frames = Number(state?.dagger?.review?.frames || 0);
    if (!frames || reviewFrame + 1 >= frames) {
      setReviewPlaying(false);
      stopReviewTimer();
      return;
    }
    setReviewFrame(reviewFrame + 1);
  }, Math.max(33, Math.round(1000 / (hz || 30))));
}

function stopReviewTimer() {
  if (reviewTimer) {
    clearInterval(reviewTimer);
    reviewTimer = null;
  }
}

function stopReviewPlayback() {
  if (reviewPlaying) setReviewPlaying(false);
  stopReviewTimer();
}

function disarmDiscard() {
  discardArmed = 0;
  $("review-discard").textContent = "丢弃";
}

$("review-play").addEventListener("click", () => {
  setReviewPlaying(!reviewPlaying);
  const review = state?.dagger?.review;
  const frames = Number(review?.frames || 0);
  if (reviewPlaying && frames && reviewFrame + 1 >= frames) setReviewFrame(0, review);
  if (reviewPlaying) startReviewTimer(review?.hz || 30); else stopReviewTimer();
});
$("review-scrub").addEventListener("input", () => {
  setReviewPlaying(false);
  stopReviewTimer();
  setReviewFrame(Number($("review-scrub").value));
});
$("review-prev").addEventListener("click", () => { setReviewPlaying(false); stopReviewTimer(); setReviewFrame(reviewFrame - 1); });
$("review-next").addEventListener("click", () => { setReviewPlaying(false); stopReviewTimer(); setReviewFrame(reviewFrame + 1); });
$("review-keep").addEventListener("click", () => daggerCommand("keep"));
$("review-discard").addEventListener("click", () => {
  // Real corrections are expensive to take again: the discard takes a second click within a few
  // seconds of the first.
  const now = Date.now();
  if (discardArmed && now - discardArmed <= 5000) {
    disarmDiscard();
    daggerCommand("discard");
    return;
  }
  discardArmed = now;
  $("review-discard").textContent = "确认丢弃";
  setTimeout(() => { if (discardArmed === now) disarmDiscard(); }, 5200);
});
for (const id of ["head", "wrist"]) {
  $(`review-${id}`).addEventListener("error", () => {
    reviewSrc[id] = null;
    $(`review-${id}`).hidden = true;
    $(`review-${id}-missing`).hidden = false;
  });
}
window.addEventListener("pagehide", stopReviewPlayback);

// The save location's editor and its in-page folder picker. "应用" checks with the server and
// remembers the folder for the next start; whatever it says, the previous folder stands.
function daggerDataDirEditor(open) {
  $("dagger-data-dir-editor").hidden = !open;
  if (open) {
    $("dagger-data-dir-input").value = state?.dagger?.data_dir || "";
    $("dagger-data-dir-picker").hidden = true;
  }
}

async function applyDaggerDataDir(path) {
  try {
    await api("/api/dagger/data-dir", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Control-Token": token },
      body: JSON.stringify({ path }),
    });
    toast(`DAgger 数据保存位置已设为 ${path}`);
    daggerDataDirEditor(false);
    $("dagger-data-dir-picker").hidden = true;
    await refreshState();
    return true;
  } catch (error) {
    toast(error.message, true);
    return false;
  }
}

let pickerPath = null;
let pickerParent = null;

async function browseDaggerDataDir(path) {
  try {
    const view = await api(`/api/dagger/data-dir/browse?path=${encodeURIComponent(path || "")}`);
    pickerPath = view.path;
    pickerParent = view.parent;
    $("dagger-data-dir-picker").hidden = false;
    $("picker-path").textContent = view.path;
    $("picker-up").disabled = !view.parent;
    const list = $("picker-list");
    list.replaceChildren();
    for (const name of view.directories) {
      const child = view.path === "/" ? `/${name}` : `${view.path}/${name}`;
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.className = "text-button";
      button.textContent = name + "/";
      button.addEventListener("click", () => browseDaggerDataDir(child));
      item.append(button);
      list.append(item);
    }
    if (!view.directories.length) {
      const empty = document.createElement("li");
      empty.className = "help";
      empty.textContent = "（没有子文件夹）";
      list.append(empty);
    }
  } catch (error) {
    toast(error.message, true);
  }
}

$("dagger-data-dir-edit").addEventListener("click", () => daggerDataDirEditor(true));
$("dagger-data-dir-cancel").addEventListener("click", () => daggerDataDirEditor(false));
$("dagger-data-dir-apply").addEventListener("click", () => applyDaggerDataDir($("dagger-data-dir-input").value.trim()));
$("dagger-data-dir-browse").addEventListener("click", () => browseDaggerDataDir($("dagger-data-dir-input").value.trim()));
$("picker-up").addEventListener("click", () => browseDaggerDataDir(pickerParent));
$("picker-create").addEventListener("click", async () => {
  const name = $("picker-newname").value.trim();
  if (!name || !pickerPath) return;
  try {
    const view = await api("/api/dagger/data-dir/create", {
      method: "POST", headers: { "Content-Type": "application/json", "X-Control-Token": token },
      body: JSON.stringify({ parent: pickerPath, name }),
    });
    $("picker-newname").value = "";
    await browseDaggerDataDir(view.path);
  } catch (error) {
    toast(error.message, true);
  }
});
$("picker-choose").addEventListener("click", () => applyDaggerDataDir(pickerPath));
$("picker-close").addEventListener("click", () => { $("dagger-data-dir-picker").hidden = true; });
$("dagger-copy-path").addEventListener("click", async () => {
  const path = state?.dagger?.review?.raw_episode;
  if (!path) return;
  try {
    await navigator.clipboard.writeText(path);
    toast(`已复制：${path}`);
  } catch (_) {
    toast(`路径：${path}`);
  }
});
$("dagger-focus").addEventListener("click", () => {
  daggerKeyboard = !daggerKeyboard;
  $("dagger-focus").textContent = daggerKeyboard ? "停用手型数字键" : "启用手型数字键";
  if (daggerKeyboard) $("dagger-controls").focus();
});
window.addEventListener("keydown", (event) => {
  const target = event.target;
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey || target?.isContentEditable ||
      ["INPUT", "TEXTAREA", "SELECT"].includes(target?.tagName)) return;
  if (event.key.toLowerCase() === "a" && !$("dagger-start").disabled &&
      $("dagger-controls").getClientRects().length) {
    event.preventDefault();
    daggerCommand("start");
    return;
  }
  // Once enabled the keys stay enabled until the takeover ends or the button toggles them off;
  // whether a key applies right now is the runner's call, and its reply is shown.
  if (!daggerKeyboard || !daggerOwner) return;
  if (event.key === "4") { event.preventDefault(); toast("4 为脚本控制源，不适用于 G7 手部接管", true); return; }
  if (["1","2","3","5","6"].includes(event.key)) { event.preventDefault(); daggerCommand("key", event.key); }
});
const daggerSimulation = () => Boolean(state?.dagger?.available) && state.dagger.simulation !== false;
$("robot-stop").addEventListener("click", async () => {
  // Two offers before a stop, both optional to answer: a takeover still recording (确定 deletes
  // this run's episodes and stops), and a finished recording still waiting for its review. The
  // stop itself is never refused.
  const dg = state?.dagger?.available ? state.dagger : null;
  const review = dg?.review ?? null;
  const waiting = Boolean(review && !review.decision);
  const recording = Boolean(dg && dg.simulation === false && dg.phase !== "finished" && !review && dg.rows > 0);
  let deleteEpisode = false;
  if (recording && typeof window.confirm === "function"
      && !window.confirm(`有 1 条接管录制尚未结束（${dg.rows} 帧）。确定 = 停止并删除这条录制；取消 = 回到页面先结束录制（任务完成后按 2，或点“手动结束 DAgger 录制”）`)) {
    return;
  }
  deleteEpisode = recording;
  if (waiting && typeof window.confirm === "function") {
    const deletable = ["review", "unkeepable", "keep_failed", "discard_failed"].includes(review.state);
    const message = deletable
      ? "有 1 条接管录制尚未审查。确定 = 停止并删除这条录制；取消 = 回到页面先审查"
      : "有 1 条接管录制正在整理，停止后它将留在录制目录里、不归档。仍要停止吗？";
    if (!window.confirm(message)) return;
    if (deletable) await daggerCommand("discard");
  }
  if (!waiting) {
    return mutate("robot-stop", "/api/robot/stop", deleteEpisode ? { delete_episode: true } : {},
      state?.dagger?.simulation === false ? (deleteEpisode ? "已删除未结束的录制，正在退出真机客户端" : "接管录制已关闭，正在退出真机客户端")
        : daggerSimulation() ? "模拟执行已停止" : "已发送 Ctrl-C，正在退出真机客户端");
  }
  return mutate("robot-stop", "/api/robot/stop", {},
    state?.dagger?.simulation === false ? "已删除未审查的录制，正在退出真机客户端"
      : daggerSimulation() ? "已删除未审查的录制，模拟执行已停止" : "已删除未审查的录制，正在退出真机客户端");
});
$("robot-emergency-stop").addEventListener("click", () => mutate("robot-emergency-stop", "/api/robot/emergency-stop", {},
  state?.dagger?.simulation === false ? "紧急停止已触发：D 禁用 → 保存 JSON → Ctrl-C；接管已锁定"
    : daggerSimulation() ? "模拟急停已锁定" : "紧急停止已触发：D 禁用 → 保存 JSON → Ctrl-C"));
$("infer-once").addEventListener("click", () => {
  try {
    const values = JSON.parse($("state17").value);
    if (!Array.isArray(values) || values.length !== 17 || !values.every((value) => typeof value === "number" && Number.isFinite(value))) throw new Error("state17 需要是含 17 个有限数字的 JSON 数组");
    mutate("infer-once", "/api/inference", { prompt: $("prompt").value.trim(), state: values }, "单次推理已提交");
  } catch (error) { toast(error.message, true); }
});

$("download-actions").addEventListener("click", () => {
  if (!result) return;
  const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a"); link.href = url; link.download = `biyivla-${result.mode}-${Date.now()}.json`;
  link.download = `biyivla-${result.model_family || selectedFamily}-${result.mode}-${Date.now()}.json`;
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$("clear-logs").addEventListener("click", () => { $("log-output").replaceChildren(); displayedLogs = 0; $("log-count").textContent = "0 条"; });
for (const button of document.querySelectorAll("[data-fullscreen]")) button.addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $(button.dataset.fullscreen).requestFullscreen();
  } catch (error) { toast(`无法全屏：${error.message}`, true); }
});
for (const key of ["head", "wrist"]) $(`${key}-stream`).addEventListener("error", () => {
  retryAt[key] = Date.now() + 2000;
  $(`${key}-stream`).removeAttribute("src");
  $(`${key}-stream`).hidden = true;
  $(`${key}-empty`).hidden = false;
  $(`${key}-live`).hidden = true;
});
for (const link of document.querySelectorAll(".nav-link")) link.addEventListener("click", () => {
  document.querySelectorAll(".nav-link").forEach((item) => item.classList.toggle("active", item === link));
});
$("robot").querySelector("details").addEventListener("toggle", () => requestAnimationFrame(drawChart));
window.addEventListener("resize", drawChart);

let stateInFlight = false;
let lastLogRefresh = 0;

function takeoverActive() {
  if (pending.size > 0) return true;
  const dg = state?.dagger;
  if (!dg?.available) return false;
  if (["waiting", "armed", "correcting", "returning", "mode_switching", "switching", "confirmed"].includes(dg.phase)) return true;
  return Boolean(dg.review && !dg.review.decision);
}

async function poll() {
  if (!stateInFlight) {
    stateInFlight = true;
    try {
      await refreshState();
    } finally {
      stateInFlight = false;
    }
    if (online && Date.now() - lastLogRefresh >= 1000) {
      lastLogRefresh = Date.now();
      try { await refreshLogs(); } catch (_) { /* Next poll retries. */ }
    }
  }
  setTimeout(poll, takeoverActive() ? 250 : 1000);
}

async function init() {
  try {
    const values = JSON.parse(localStorage.getItem("biyivla.console.form.v1") || "{}");
    for (const [id, value] of Object.entries(values)) if ($(id) && typeof value === "string") $(id).value = value;
  } catch (_) { /* Use defaults. */ }
  selectedFamily = ["pi05", "g05"].includes($("model-family").value) ? $("model-family").value : "pi05";
  $("model-family").value = selectedFamily;
  if (selectedFamily === "g05") $("num-steps").value = 4;
  renderMode();
  await refreshState();
  if (catalogFamily !== selectedFamily) await refreshCheckpoints();
  await scanDevices(false);
  poll();
}
function clock() { $("clock").textContent = new Date().toLocaleString("zh-CN", { timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }); }
clock(); setInterval(clock, 1000);
init();
