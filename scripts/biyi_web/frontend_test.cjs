// Run with node --test scripts/biyi_web/frontend_test.cjs. No browser or hardware is used.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "static/index.html"), "utf8");
const source = fs.readFileSync(path.join(__dirname, "static/app.js"), "utf8");
const withoutStartup = source.replace(/\nclock\(\); setInterval\(clock, 1000\);\ninit\(\);\s*$/, "\n");
assert.notEqual(withoutStartup, source, "Remove automatic polling in the offline test harness");

class Element {
  constructor() {
    this.value = "";
    this.textContent = "";
    this.lastChild = { textContent: "" };
    this.classList = { add() {}, toggle() {} };
    this.listeners = {};
    this.attributes = new Map();
  }
  addEventListener(name, callback) { this.listeners[name] = callback; }
  setAttribute(name, value) { this.attributes.set(name, value); }
  hasAttribute(name) { return this.attributes.has(name); }
  removeAttribute(name) { this.attributes.delete(name); }
  querySelector() { return this.details ||= new Element(); }
  contains(target) { return target === this; }
  focus() {}
}

function readyState(family = "pi05", mode = "rtc") {
  return {
    model: {
      state: "running", pid: 16881,
      config: { model_family: family, checkpoint: "run/1203", device: "cuda:0", num_steps: 10, seed: 0,
        mode, action_horizon: family === "pi05" ? 50 : 32 },
    },
    robot: { state: "stopped", pid: null, config: {}, emergency: {} },
    cameras: {
      state: "running", serials: { head: "D455", wrist: "D405" },
      streams: Object.fromEntries(["head", "wrist"].map((key) => [key, { fresh: true, fps: 30, age_ms: 18 }])),
    },
    inference: { state: "idle", result: null, error: null },
    settings: { policy_port: 8000, checkpoint_root: "/checkpoints" },
  };
}

function page(snapshot = readyState(), prompt = "") {
  const elements = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => [match[1], new Element()]));
  elements.get("horizon").value = "8";
  elements.get("prompt").value = prompt;
  const windowEvents = {};
  const context = vm.createContext({
    scenario: snapshot,
    document: {
      getElementById(id) {
        assert.ok(elements.has(id), `Missing HTML element: ${id}`);
        return elements.get(id);
      },
      querySelectorAll() { return []; },
    },
    window: { location: { host: "127.0.0.1:7860" }, addEventListener(name, callback) { windowEvents[name] = callback; } },
    localStorage: { setItem() {} },
    fetch() { throw new Error("Offline UI tests must not send API commands"); },
  });
  vm.runInContext(withoutStartup, context);
  vm.runInContext("state = scenario; selectedFamily = state.model.config.model_family; online = true; render();", context);
  return {
    key: (event) => windowEvents.keydown(event),
    network: (fn) => { context.fetch = fn; context.setTimeout = () => 0; context.clearTimeout = () => {}; },
    get: (id) => elements.get(id),
    run: (code) => vm.runInContext(`${code}; render();`, context),
    input(value) {
      elements.get("prompt").value = value;
      elements.get("prompt").listeners.input();
    },
  };
}

test("loaded RTC model and fresh cameras explain an empty task prompt", () => {
  const ui = page();
  assert.equal(ui.get("model-status").textContent, "运行中");
  assert.equal(ui.get("camera-status").textContent, "2 / 2");
  assert.equal(ui.get("robot-prepare").disabled, true);
  assert.match(ui.get("robot-prepare-message").textContent, /请先填写上方的任务指令/);
  assert.match(ui.get("robot-prepare").title, /灰色示例不是已填写内容/);
  assert.equal(ui.get("robot-prepare-message").hidden, false);
});

test("typing a task enables connection immediately; clearing it disables connection", () => {
  const ui = page();
  ui.input("Pull the inner basket out of the air fryer.");
  assert.equal(ui.get("robot-prepare").disabled, false);
  assert.equal(ui.get("infer-once").disabled, false);
  assert.match(ui.get("robot-prepare-message").textContent, /已就绪/);
  ui.input("  \n ");
  assert.equal(ui.get("robot-prepare").disabled, true);
  assert.equal(ui.get("infer-once").disabled, true);
  ui.input("x".repeat(4001));
  assert.equal(ui.get("robot-prepare").disabled, true);
  assert.match(ui.get("robot-prepare-message").textContent, /不能超过 4000/);
});

for (const [family, mode] of [["pi05", "standard"], ["pi05", "rtc"], ["g05", "standard"], ["g05", "rtc"]]) {
  test(`${family} ${mode} enables preparation once all prerequisites are satisfied`, () => {
    const ui = page(readyState(family, mode), "pick basket");
    assert.equal(ui.get("robot-prepare").disabled, false);
    assert.equal(ui.get("robot-enable").disabled, true);
    assert.equal(ui.get("robot-stop").disabled, true);
    assert.equal(ui.get("robot-emergency-stop").disabled, true);
  });
}

test("each missing dependency is visible without enabling preparation", () => {
  const ui = page(readyState(), "pick basket");
  ui.run('state.model.state = "starting"; state.cameras.streams.wrist.fresh = false; state.inference.state = "running"');
  assert.equal(ui.get("robot-prepare").disabled, true);
  const message = ui.get("robot-prepare-message").textContent;
  assert.match(message, /等待模型加载完成/);
  assert.match(message, /腕部相机/);
  assert.match(message, /等待单次推理完成/);
  ui.run('state.cameras.state = "stopped"; state.cameras.streams = {}');
  assert.match(ui.get("robot-prepare-message").textContent, /请先连接两路相机/);
});

test("pending requests and an offline console keep preparation disabled", () => {
  const ui = page(readyState(), "pick basket");
  ui.run('pending.add("robot-prepare")');
  assert.equal(ui.get("robot-prepare").disabled, true);
  assert.match(ui.get("robot-prepare-message").textContent, /正在提交/);
  ui.run('pending.clear(); online = false');
  assert.equal(ui.get("robot-prepare").disabled, true);
  assert.match(ui.get("robot-prepare-message").textContent, /控制台恢复连接/);
});

test("emergency stop remains available with missing prompt or stale cameras", () => {
  const snapshot = readyState();
  snapshot.robot = { state: "running", pid: 1234, config: {}, emergency: {} };
  snapshot.cameras.streams.wrist.fresh = false;
  const ui = page(snapshot);
  assert.equal(ui.get("robot-prepare").disabled, true);
  assert.equal(ui.get("robot-prepare-message").hidden, true);
  assert.equal(ui.get("robot-stop").disabled, false);
  assert.equal(ui.get("robot-emergency-stop").disabled, false);
});

for (const phase of ["starting", "awaiting_enable", "enabling", "running"]) {
  test(`normal stop is available during ${phase}, regardless of model, cameras, or prompt`, () => {
    const snapshot = readyState();
    snapshot.robot = { state: phase, pid: 1234, config: {}, emergency: {} };
    snapshot.model.state = "error";
    snapshot.model.pid = null;
    snapshot.cameras.state = "stopped";
    snapshot.cameras.streams = {};
    const ui = page(snapshot);
    assert.equal(ui.get("robot-stop").disabled, false);
    assert.equal(ui.get("robot-emergency-stop").disabled, false);
    ui.run("online = false");
    assert.equal(ui.get("robot-stop").disabled, true);
  });
}

test("stop requests disable duplicate clicks and enable; both exit paths stay separate", () => {
  const snapshot = readyState();
  snapshot.robot = { state: "awaiting_enable", pid: 1234, config: {}, emergency: {} };
  const ui = page(snapshot, "pick basket");
  assert.equal(ui.get("robot-enable").disabled, false);
  for (const button of ["robot-stop", "robot-emergency-stop"]) {
    ui.run(`pending.clear(); pending.add("${button}")`);
    assert.equal(ui.get("robot-enable").disabled, true);
    assert.equal(ui.get("robot-stop").disabled, true);
    assert.equal(ui.get("robot-emergency-stop").disabled, true);
  }
  ui.run('pending.clear(); state.robot.state = "stopping"');
  assert.equal(ui.get("robot-stop").disabled, true);
  assert.match(ui.get("robot-stop").lastChild.textContent, /正在停止/);
  assert.match(ui.get("robot-progress-title").textContent, /Ctrl-C/);
  ui.run('state.robot.state = "emergency_stopping"');
  assert.equal(ui.get("robot-stop").disabled, true);
  assert.match(ui.get("robot-progress-title").textContent, /紧急停止/);
  ui.run('state.robot.state = "stopped"; state.robot.pid = null');
  assert.equal(ui.get("robot-stop").disabled, true);
});

for (const [family, checked, effective] of [
  ["pi05", false, false], ["pi05", true, true], ["g05", true, false],
]) {
  test(`${family} Grasp hold checkbox ${checked} requests ${effective}`, () => {
    assert.doesNotMatch(html.match(/<input[^>]+id="hand-hold"[^>]*>/)[0], /\bchecked\b/);
    const ui = page(readyState(family), "correct grasp");
    assert.equal(ui.get("hand-hold").disabled, family === "g05");
    ui.get("hand-hold").checked = checked;
    ui.run('mutate = (id, route, payload) => { $("hold-status").sent = {route, payload}; }');
    ui.get("robot-prepare").listeners.click();
    assert.equal(ui.get("hold-status").sent.route, "/api/robot/prepare");
    assert.equal(ui.get("hold-status").sent.payload.hand_hold, effective);
  });
}

if (process.env.G7_HTTP_BASE) test("actual G7 button sends HTTP through separate simulation runner", async () => {
  const base = process.env.G7_HTTP_BASE;
  const snapshot = await (await fetch(base + "/api/state")).json();
  const ui = page(snapshot);
  ui.network((url, options) => fetch(base + url, options));
  ui.run(`token = ${JSON.stringify(snapshot.control_token)}`);
  assert.equal(ui.get("dagger-start").disabled, false);
  await ui.get("dagger-start").listeners.click();
  await ui.get("dagger-start").listeners.click(); // duplicate must leave one recording session
  let state;
  for (let n=0; n<100; n++) {
    state = await (await fetch(base+"/api/state")).json();
    if (state.dagger.phase === "correcting") break;
    await new Promise(resolve => setTimeout(resolve,20));
  }
  assert.equal(state.dagger.phase, "correcting");
  assert.equal(state.dagger.writers,1);
  assert.equal(state.dagger.arm_matches,true);
  await ui.get("robot-stop").listeners.click();
  state = await (await fetch(base+"/api/state")).json();
  assert.equal(state.dagger.state,"stopped");
});

test("mode key requires session ownership and focused panel, never input typing", () => {
  const snapshot=readyState();
  snapshot.dagger={available:true,state:"running",phase:"returning"};
  const ui=page(snapshot);
  const sent=[];
  ui.run('daggerCommand = (op,key) => { $("dagger-status").sent = {op,key}; }');
  ui.get("dagger-focus").listeners.click();
  const panel=ui.get("dagger-controls");
  const event={key:"2",target:panel,preventDefault() {}};
  ui.key(event);
  assert.equal(ui.get("dagger-status").sent, undefined);
  ui.run('daggerOwner = "test-owner"');
  ui.key({...event,target:{tagName:"INPUT"}});
  ui.key({...event,target:{isContentEditable:true}});
  ui.key({...event,repeat:true});
  assert.equal(ui.get("dagger-status").sent, undefined);
  ui.key(event);
  assert.equal(ui.get("dagger-status").sent.op,"key");
  assert.equal(ui.get("dagger-status").sent.key,"2");
});

for (const key of ["1","2","3","5","6"]) test(`G7 mode key ${key} stays scoped to owned panel`, () => {
  const snapshot=readyState();
  snapshot.dagger={available:true,state:"running",phase:"correcting"};
  const ui=page(snapshot);
  ui.run('daggerOwner="owner"; daggerCommand=(op,key)=>{ $("dagger-status").sent={op,key}; }');
  ui.get("dagger-focus").listeners.click();
  const event={key,target:ui.get("dagger-controls"),preventDefault(){}};
  // 输入类焦点仍吞掉按键；启用后普通焦点（含面板外）不再被页面拦截，由执行端裁决。
  for (const target of [{tagName:"INPUT"},{tagName:"TEXTAREA"},{tagName:"SELECT"},{isContentEditable:true}]) ui.key({...event,target});
  assert.equal(ui.get("dagger-status").sent,undefined);
  ui.key(event);
  assert.equal(ui.get("dagger-status").sent.key,key);
  assert.equal(ui.get("dagger-status").sent.op,"key");
});
test("key 4 explains SCRIPT source and never sends G7 or arm commands", () => {
  const snapshot=readyState();
  snapshot.dagger={available:true,state:"running",phase:"correcting"};
  const ui=page(snapshot);
  ui.run('daggerOwner="owner"; toast=(message)=>{$("dagger-status").message=message;}; daggerCommand=()=>{throw new Error("no command expected");}');
  ui.get("dagger-focus").listeners.click();
  ui.key({key:"4",target:ui.get("dagger-controls"),preventDefault(){}});
  assert.match(ui.get("dagger-status").message,/脚本控制源/);
});
