// Run with node --test scripts/biyi_web/evaluation_frontend_test.cjs.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const html = fs.readFileSync(path.join(__dirname, "static/evaluation.html"), "utf8");
const source = fs.readFileSync(path.join(__dirname, "static/evaluation.js"), "utf8");
const withoutStartup = source.replace(/\ninitEvaluation\(\);\s*$/, "\n");
assert.notEqual(withoutStartup, source);
const stepIds = ["grasp_pose", "above_motor", "grasp_motor", "above_fixture", "place_motor", "return_home"];
const weights = [10, 10, 25, 20, 25, 10];

async function page() {
  const created = [];
  const requests = [];
  let failSave = false;
  class Element {
    constructor(tag = "") { this.tag = tag; this.value = ""; this.children = []; }
    append(...children) { this.children.push(...children); }
    replaceChildren(...children) { this.children = children; }
    setAttribute() {}
    addEventListener(name, callback) { (this.listeners ||= {})[name] = callback; }
    querySelectorAll() {
      return [...radios(), ...["model", "mode", "checkpoint", "notes"].map((id) => elements.get(`evaluation-${id}`))];
    }
  }
  const radios = () => created.filter((element) => element.type === "radio");
  const elements = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map((match) => [match[1], new Element()]));
  elements.get("evaluation-saved").hidden = true;
  const context = vm.createContext({
    document: {
      getElementById(id) { assert.ok(elements.has(id), `Missing HTML element: ${id}`); return elements.get(id); },
      createElement(tag) { const element = new Element(tag); created.push(element); return element; },
      createTextNode(text) { return { textContent: text }; },
      querySelector(selector) {
        const name = selector.match(/name="([^"]+)"/)[1];
        return radios().find((input) => input.name === name && input.checked);
      },
      querySelectorAll() { return radios(); },
    },
    async fetch(url, options = {}) {
      if (url === "/api/evaluations/config") return { ok: true, json: async () => ({
        steps: stepIds.map((id, index) => ({ id, label: id, weight_percent: weights[index] })), directory: "/tmp/evaluations",
        context: { model_family: "g05", checkpoint: "run/1203", mode: "rtc" },
      }) };
      if (url === "/api/state") return { ok: true, json: async () => ({ control_token: "test-token" }) };
      assert.equal(url, "/api/evaluations");
      requests.push(options);
      if (failSave) return { ok: false, json: async () => ({ error: "磁盘空间不足" }) };
      return { ok: true, json: async () => ({ path: "/tmp/evaluations/saved.json",
        download_url: "/api/evaluations/saved.json", record: { success_rate_percent: 65, success_count: 4 } }) };
    },
  });
  vm.runInContext(withoutStartup, context);
  await vm.runInContext("initEvaluation()", context);
  return {
    get: (id) => elements.get(`evaluation-${id}`),
    requests,
    radios,
    choose(index, success) {
      for (const input of radios().filter((input) => input.name === stepIds[index])) input.checked = input.value === String(success);
      vm.runInContext("renderEvaluation()", context);
    },
    change(id, value) { elements.get(`evaluation-${id}`).value = value; vm.runInContext("renderEvaluation()", context); },
    save: () => vm.runInContext("saveEvaluation({ preventDefault() {} })", context),
    reset: () => elements.get("evaluation-reset").listeners.click(),
    failSave: (value) => { failSave = value; },
  };
}

test("evaluation requires six explicit answers and prefills the loaded model", async () => {
  const ui = await page();
  assert.equal(ui.radios().length, 12);
  assert.ok(ui.radios().every((input) => !input.checked && input.required));
  assert.equal(ui.get("model").value, "g05");
  assert.equal(ui.get("checkpoint").value, "run/1203");
  assert.equal(ui.get("mode").value, "rtc");
  assert.equal(ui.get("save").disabled, true);
  assert.equal(ui.get("rate").textContent, "—");
  for (let i = 0; i < 5; i++) ui.choose(i, true);
  assert.equal(ui.get("save").disabled, true);
  assert.equal(ui.get("rate").textContent, "—");
  await ui.save();
  assert.equal(ui.requests.length, 0);
});

test("the first four successes display 65% and save the exact choices with download", async () => {
  const ui = await page();
  for (let i = 0; i < 6; i++) ui.choose(i, i < 4);
  assert.equal(ui.get("rate").textContent, "65.00%");
  assert.equal(ui.get("bar").value, 65);
  assert.equal(ui.get("task").textContent, "未成功");
  assert.equal(ui.get("save").disabled, false);
  const saving = ui.save();
  assert.equal(ui.get("save").disabled, true);
  assert.ok(ui.radios().every((input) => input.disabled));
  await saving;
  const request = ui.requests[0];
  assert.equal(request.method, "POST");
  assert.equal(request.headers["X-Control-Token"], "test-token");
  assert.deepEqual(JSON.parse(request.body).results, Object.fromEntries(stepIds.map((id, i) => [id, i < 4])));
  assert.equal(ui.get("saved").hidden, false);
  assert.match(ui.get("saved-summary").textContent, /65\.00%/);
  assert.equal(ui.get("download").href, "/api/evaluations/saved.json");
  assert.equal(ui.get("save").disabled, true);
  await ui.save();
  assert.equal(ui.requests.length, 1);
  ui.change("notes", "新备注");
  assert.equal(ui.get("save").disabled, false);
});

test("two successes score differently depending on their weights", async () => {
  const ui = await page();
  for (let i = 0; i < 6; i++) ui.choose(i, i < 2);
  assert.equal(ui.get("rate").textContent, "20.00%");
  for (let i = 0; i < 6; i++) ui.choose(i, i === 2 || i === 4);
  assert.equal(ui.get("rate").textContent, "50.00%");
  assert.equal(ui.get("bar").value, 50);
});

test("all failed steps remain a valid evaluation with a zero success rate", async () => {
  const ui = await page();
  for (let i = 0; i < 6; i++) ui.choose(i, false);
  assert.equal(ui.get("rate").textContent, "0.00%");
  assert.equal(ui.get("task").textContent, "未成功");
  assert.equal(ui.get("save").disabled, false);
  for (let i = 0; i < 6; i++) ui.choose(i, true);
  assert.equal(ui.get("rate").textContent, "100.00%");
  assert.equal(ui.get("task").textContent, "成功");
});

test("write failure keeps all answers and allows a retry", async () => {
  const ui = await page();
  for (let i = 0; i < 6; i++) ui.choose(i, i < 4);
  ui.failSave(true);
  await ui.save();
  assert.equal(ui.get("error").hidden, false);
  assert.match(ui.get("error").textContent, /磁盘空间不足/);
  assert.equal(ui.get("saved").hidden, true);
  assert.equal(ui.get("save").disabled, false);
  assert.ok(ui.radios().every((input) => !input.disabled));
  assert.equal(ui.get("rate").textContent, "65.00%");
  ui.failSave(false);
  await ui.save();
  assert.equal(ui.get("error").hidden, true);
  assert.equal(ui.get("saved").hidden, false);
});

test("reset starts a new trial while keeping the model and the previous download", async () => {
  const ui = await page();
  for (let i = 0; i < 6; i++) ui.choose(i, i < 4);
  await ui.save();
  ui.change("notes", "本次试验");
  ui.reset();
  assert.ok(ui.radios().every((input) => !input.checked));
  assert.equal(ui.get("notes").value, "");
  assert.equal(ui.get("checkpoint").value, "run/1203");
  assert.equal(ui.get("save").disabled, true);
  assert.equal(ui.get("saved").hidden, false);
  for (let i = 0; i < 6; i++) ui.choose(i, i < 4);
  assert.equal(ui.get("save").disabled, false);
});
