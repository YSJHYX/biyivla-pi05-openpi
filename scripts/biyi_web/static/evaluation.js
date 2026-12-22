"use strict";

const evaluationElement = (id) => document.getElementById(id);
let evaluationSteps = [];
let evaluationToken = "";
let evaluationSaving = false;
let evaluationSavedPayload = "";

async function evaluationApi(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
  return data;
}

function evaluationPayload() {
  const results = {};
  for (const step of evaluationSteps) {
    const selected = document.querySelector(`input[name="${step.id}"]:checked`);
    if (selected) results[step.id] = selected.value === "true";
  }
  return {
    results,
    model_family: evaluationElement("evaluation-model").value,
    checkpoint: evaluationElement("evaluation-checkpoint").value.trim(),
    mode: evaluationElement("evaluation-mode").value,
    notes: evaluationElement("evaluation-notes").value.trim(),
  };
}

function renderEvaluation() {
  const payload = evaluationPayload();
  const values = Object.values(payload.results);
  const complete = evaluationSteps.length === 6 && values.length === 6;
  const successes = values.filter(Boolean).length;
  const successPercent = evaluationSteps.reduce(
    (total, step) => total + (payload.results[step.id] ? step.weight_percent : 0), 0
  );
  evaluationElement("evaluation-progress").textContent = `${values.length} / 6 已选`;
  evaluationElement("evaluation-rate").textContent = complete ? `${successPercent.toFixed(2)}%` : "—";
  evaluationElement("evaluation-count").textContent = complete ? `${successes} / 6 项成功` : "等待完成全部选择";
  evaluationElement("evaluation-bar").value = successPercent;
  evaluationElement("evaluation-task").textContent = complete ? (successes === 6 ? "成功" : "未成功") : "待评估";
  const unchanged = evaluationSavedPayload === JSON.stringify(payload);
  evaluationElement("evaluation-save").disabled = !complete || evaluationSaving || !evaluationToken || unchanged;
  evaluationElement("evaluation-save").textContent = evaluationSaving ? "正在保存…" : unchanged ? "本次结果已保存" : "计算并保存 JSON";
  evaluationElement("evaluation-reset").disabled = evaluationSaving;
  evaluationElement("evaluation-save-status").textContent = evaluationSaving ? "正在写入本机 JSON 文件…"
    : !complete ? "请先为全部六项选择是或否。"
    : unchanged ? "本次结果已保存，可下载文件或清空选择开始下一次评估。"
    : "已完成六项选择，可以保存。";
}

function createEvaluationStep(step, index) {
  const fieldset = document.createElement("fieldset");
  fieldset.className = "evaluation-step";
  const legend = document.createElement("legend");
  const number = document.createElement("span");
  number.textContent = String(index + 1).padStart(2, "0");
  legend.append(number, document.createTextNode(`${step.label}（权重 ${step.weight_percent}%）`));
  fieldset.append(legend);
  const choices = document.createElement("div");
  choices.className = "evaluation-choices";
  for (const [value, label] of [["true", "是 · 成功"], ["false", "否 · 未成功"]]) {
    const choice = document.createElement("label");
    choice.className = "evaluation-choice";
    const input = document.createElement("input");
    input.type = "radio";
    input.name = step.id;
    input.value = value;
    input.required = true;
    choice.append(input, document.createTextNode(label));
    choices.append(choice);
  }
  fieldset.append(choices);
  return fieldset;
}

async function saveEvaluation(event) {
  event.preventDefault();
  if (evaluationElement("evaluation-save").disabled) return;
  const payload = evaluationPayload();
  evaluationSaving = true;
  evaluationElement("evaluation-error").hidden = true;
  // Freeze the choices and metadata so the saved summary always matches the form.
  for (const element of evaluationElement("evaluation-form").querySelectorAll("input, select, textarea")) element.disabled = true;
  renderEvaluation();
  try {
    const saved = await evaluationApi("/api/evaluations", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Control-Token": evaluationToken },
      body: JSON.stringify(payload),
    });
    evaluationSavedPayload = JSON.stringify(payload);
    evaluationElement("evaluation-saved").hidden = false;
    evaluationElement("evaluation-saved-path").textContent = saved.path;
    evaluationElement("evaluation-saved-summary").textContent = `步骤成功率 ${saved.record.success_rate_percent.toFixed(2)}% · ${saved.record.success_count} / 6 项成功`;
    evaluationElement("evaluation-download").href = saved.download_url;
  } catch (error) {
    evaluationElement("evaluation-error").textContent = `保存失败：${error.message}。当前选择已保留，请重试。`;
    evaluationElement("evaluation-error").hidden = false;
  } finally {
    evaluationSaving = false;
    for (const element of evaluationElement("evaluation-form").querySelectorAll("input, select, textarea")) element.disabled = false;
    renderEvaluation();
  }
}

async function initEvaluation() {
  try {
    const [config, state] = await Promise.all([evaluationApi("/api/evaluations/config"), evaluationApi("/api/state")]);
    if (config.steps.reduce((total, step) => total + step.weight_percent, 0) !== 100) {
      throw new Error("评估权重缺失或总和不为 100%");
    }
    evaluationSteps = config.steps;
    evaluationToken = state.control_token;
    evaluationElement("evaluation-steps").replaceChildren(...evaluationSteps.map(createEvaluationStep));
    evaluationElement("evaluation-steps").setAttribute("aria-busy", "false");
    evaluationElement("evaluation-directory").textContent = config.directory;
    for (const key of ["model_family", "checkpoint", "mode"]) {
      const id = { model_family: "model", checkpoint: "checkpoint", mode: "mode" }[key];
      evaluationElement(`evaluation-${id}`).value = config.context[key] || "";
    }
    evaluationElement("evaluation-context").textContent = config.context.model_family
      ? "已填入最近加载的模型配置，请核对是否对应本次评估。"
      : "尚未加载模型，可手动填写评估信息。";
    renderEvaluation();
  } catch (error) {
    evaluationElement("evaluation-error").textContent = `加载评估页面失败：${error.message}。请确认控制台已更新并重新启动，然后刷新本页。`;
    evaluationElement("evaluation-error").hidden = false;
    evaluationElement("evaluation-steps").textContent = "评估项加载失败，请刷新页面重试。";
    evaluationElement("evaluation-steps").setAttribute("aria-busy", "false");
  }
}

evaluationElement("evaluation-form").addEventListener("input", renderEvaluation);
evaluationElement("evaluation-form").addEventListener("change", renderEvaluation);
evaluationElement("evaluation-form").addEventListener("submit", saveEvaluation);
evaluationElement("evaluation-reset").addEventListener("click", () => {
  if (evaluationSaving) return;
  for (const input of document.querySelectorAll('#evaluation-steps input[type="radio"]')) input.checked = false;
  evaluationElement("evaluation-notes").value = "";
  evaluationSavedPayload = "";
  evaluationElement("evaluation-error").hidden = true;
  renderEvaluation();
});

initEvaluation();
