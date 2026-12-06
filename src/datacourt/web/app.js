"use strict";
const $ = (id) => document.getElementById(id);
const agents = [
  {
    id: "data_detective",
    name: "Pip",
    role: "Data detective",
    short: "Inspect",
    color: "#efb590",
    bg: "#fff0e4",
    kind: "bear",
    assignment:
      "I’ll compare the training and test records and look for exact overlap.",
    description:
      "Pip follows the data trail. Exact matches across the split are structural evidence, even when accuracy looks excellent.",
  },
  {
    id: "method_auditor",
    name: "Mochi",
    role: "Method auditor",
    short: "Audit",
    color: "#b4a1e7",
    bg: "#f0eaff",
    kind: "cat",
    assignment:
      "I’ll check which features are actually available when a prediction is made.",
    description:
      "Mochi reviews the feature-availability metadata. The current auditor relies on this supplied information to spot post-outcome inputs.",
  },
  {
    id: "experiment_agent",
    name: "Byte",
    role: "Experiment agent",
    short: "Test",
    color: "#8ccab7",
    bg: "#e8f7ef",
    kind: "robot",
    assignment:
      "I’ll train the classifier and test each individual intervention on the same test records.",
    description:
      "Byte turns questions into measured experiments. Each test retrains the chosen scikit-learn classifier from scratch.",
  },
  {
    id: "repair_agent",
    name: "Wren",
    role: "Repair agent",
    short: "Repair",
    color: "#edc26b",
    bg: "#fff5db",
    kind: "dog",
    assignment:
      "I’ll remove the unavailable inputs, clean up overlap, and evaluate the repaired pipeline.",
    description:
      "Wren makes the combined repair. Test records stay fixed, while unavailable columns and overlapping training rows are removed.",
  },
  {
    id: "verification_agent",
    name: "Clover",
    role: "Verification agent",
    short: "Verify",
    color: "#94bbdf",
    bg: "#ebf4ff",
    kind: "bunny",
    assignment:
      "I’ll check the repaired split and features, preserve evaluation records, and independently rerun training.",
    description:
      "Clover runs four repair checks and three independent checks. Failing an independent check means a person should review the case. A pass applies to these checks, not to every possible ML problem.",
  },
];
const experimentNames = {
  baseline: "Original pipeline",
  uploaded: "Uploaded fitted model",
  remove_overlap: "Remove overlap",
  drop_unavailable: "Remove outcome feature",
  drop_suspected_proxies: "Drop suspected proxy",
  repaired: "Combined repair",
};
const checkNames = {
  removable_overlap_removed: "Copied records removed",
  no_declared_unavailable_features: "No declared unavailable inputs",
  evaluation_rows_preserved: "Same evaluation records",
  rerun_matches: "Independent rerun matches",
  no_overlap_beyond_chance: "No overlap beyond chance (independent)",
  no_suspected_target_proxies: "No suspected label proxies (independent)",
  test_score_consistent_with_cross_validation:
    "Test score agrees with cross-validation (independent)",
};
let events = [],
  latest = {},
  displayedExperiments = {},
  report = null,
  selected = agents[0].id,
  follow = true,
  running = false,
  replaying = false,
  replayIndex = 0,
  timer = null,
  runConfig = null;

function character(agent, desk = true) {
  const c = agent.color;
  let ears = "";
  if (agent.kind === "bear")
    ears = `<circle cx="43" cy="22" r="10" fill="${c}"/><circle cx="83" cy="22" r="10" fill="${c}"/><circle cx="43" cy="22" r="5" fill="#f7d2bb"/><circle cx="83" cy="22" r="5" fill="#f7d2bb"/>`;
  if (agent.kind === "cat")
    ears = `<path d="M39 34 37 9 56 24M71 23 89 9 87 36" fill="${c}" stroke="#9b86d1" stroke-width="2"/><path d="m42 26-1-9 8 7m29 0 8-7-1 10" fill="#e2c8e6"/>`;
  if (agent.kind === "bunny")
    ears = `<rect x="44" y="0" width="13" height="32" rx="7" fill="${c}" transform="rotate(-10 50 25)"/><rect x="72" y="0" width="13" height="32" rx="7" fill="${c}" transform="rotate(10 79 25)"/><path d="M50 8v14M78 8v14" stroke="#d6e4f5" stroke-width="5" stroke-linecap="round"/>`;
  if (agent.kind === "dog")
    ears = `<ellipse cx="39" cy="36" rx="9" ry="18" fill="#cda252" transform="rotate(15 39 36)"/><ellipse cx="88" cy="36" rx="9" ry="18" fill="#cda252" transform="rotate(-15 88 36)"/>`;
  if (agent.kind === "robot")
    ears = `<path d="M64 22V12" stroke="#569e89" stroke-width="3"/><circle cx="64" cy="9" r="4" fill="#edbb65"/><rect x="31" y="33" width="10" height="17" rx="5" fill="#65a995"/><rect x="88" y="33" width="10" height="17" rx="5" fill="#65a995"/>`;
  const head =
    agent.kind === "robot"
      ? `<rect x="38" y="22" width="51" height="39" rx="14" fill="${c}"/><rect x="44" y="29" width="39" height="23" rx="8" fill="#dff3eb"/>`
      : `<rect x="38" y="20" width="51" height="43" rx="21" fill="${c}"/>`;
  let accessory = "";
  if (agent.kind === "bear")
    accessory =
      '<path d="m44 19 5-9h28l7 9" fill="#857563"/><path d="M40 20h48" stroke="#6b6056" stroke-width="4" stroke-linecap="round"/><circle cx="86" cy="57" r="9" fill="#e2eff5aa" stroke="#647284" stroke-width="3"/><path d="m92 64 7 8" stroke="#647284" stroke-width="4" stroke-linecap="round"/>';
  if (agent.kind === "cat")
    accessory =
      '<g fill="none" stroke="#5e5686" stroke-width="2"><rect x="44" y="33" width="15" height="12" rx="4"/><rect x="68" y="33" width="15" height="12" rx="4"/><path d="M59 37h9"/></g>';
  if (agent.kind === "dog")
    accessory =
      '<path d="m83 70 10-16-3-6-5 6-4-3 4-6-7 1-1 8-8 14" fill="#75859a"/><path d="M51 23h25v7H51z" fill="#fff2d0"/>';
  if (agent.kind === "bunny")
    accessory =
      '<path d="m84 55 12 4v12c-2 7-8 10-12 12-5-3-11-6-12-12V59z" fill="#e1f1eb" stroke="#628f85" stroke-width="2"/><path d="m78 68 4 4 8-9" fill="none" stroke="#55947e" stroke-width="3" stroke-linecap="round"/>';
  const face =
    '<ellipse class="eye" cx="52" cy="39" rx="2.5" ry="3.5" fill="#344057"/><ellipse class="eye" cx="75" cy="39" rx="2.5" ry="3.5" fill="#344057"/><path d="M60 48q4 5 8 0" fill="none" stroke="#596078" stroke-width="1.7" stroke-linecap="round"/><ellipse cx="45" cy="47" rx="4" ry="2" fill="#eaa4a4" opacity=".55"/><ellipse cx="82" cy="47" rx="4" ry="2" fill="#eaa4a4" opacity=".55"/>';
  return `<svg viewBox="0 0 128 112" aria-hidden="true"><ellipse cx="64" cy="103" rx="54" ry="7" fill="#aab4ca" opacity=".23"/><path d="M45 58h38v27H45z" fill="#8b94ae"/><g class="character"><g class="legs"><path class="leg-left" d="M54 81v16h-6" fill="none" stroke="#64758e" stroke-width="6" stroke-linecap="round"/><path class="leg-right" d="M74 81v16h6" fill="none" stroke="#64758e" stroke-width="6" stroke-linecap="round"/></g>${ears}<rect x="43" y="57" width="42" height="30" rx="15" fill="${c}"/><g class="head">${head}${face}</g><path d="M61 64v10h6V64" fill="#f2f4f9"/><g class="agent-tool">${accessory}</g><ellipse class="hand hand-left" cx="38" cy="69" rx="7" ry="5" fill="${c}"/><ellipse class="hand hand-right" cx="89" cy="69" rx="7" ry="5" fill="${c}"/></g>${desk ? '<path d="M17 84v20m94-20v20" stroke="#9cacc6" stroke-width="5" stroke-linecap="round"/><rect x="9" y="77" width="110" height="9" rx="4" fill="#b6c3d8"/><rect x="9" y="75" width="110" height="7" rx="4" fill="#f9fbff"/><rect x="43" y="57" width="40" height="23" rx="3" fill="#71849f"/><rect x="47" y="60" width="32" height="17" rx="1" fill="#364b68"/><path class="screen-lines" d="M51 65h12m-12 4h21m-21 4h15" stroke="#a5d9cc" stroke-width="1.5"/><rect x="94" y="65" width="9" height="11" rx="2" fill="#e3bd98"/><path d="M103 68h3v5h-3" fill="none" stroke="#d2aa85" stroke-width="1.5"/>' : ""}</svg>`;
}
function element(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}
function setError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}
function percentage(value) {
  return `${(value * 100).toFixed(1).replace(/\.0$/, "")}%`;
}

for (const a of agents) {
  const station = element("button", "station");
  station.type = "button";
  station.dataset.agent = a.id;
  station.style.setProperty("--agent-color", a.color);
  station.setAttribute("aria-label", `${a.name}, ${a.role}. Inspect work.`);
  station.innerHTML = character(a);
  station.append(
    element(
      "span",
      "work-bubble",
      {
        data_detective: "Scanning records",
        method_auditor: "Reviewing features",
        experiment_agent: "Testing the model",
        repair_agent: "Preparing repairs",
        verification_agent: "Checking evidence",
      }[a.id],
    ),
    element("span", "state-pin", "·"),
    element("span", "station-label", a.name),
    element("span", "station-role", a.role),
  );
  station.addEventListener("click", () => {
    selected = a.id;
    follow = false;
    renderFollow();
    renderProfile();
    renderStations();
  });
  $("stations").append(station);
  const step = element("div", "track-step");
  step.dataset.agent = a.id;
  step.append(
    element("span", "track-icon", "·"),
    element("small", "", a.short),
  );
  $("workflowTrack").append(step);
}

function renderFollow() {
  $("followButton").classList.toggle("active", follow);
  $("followButton").setAttribute("aria-pressed", String(follow));
}
function renderStations() {
  $("office").classList.toggle(
    "investigating",
    running || (replaying && replayIndex < events.length),
  );
  for (const a of agents) {
    const event = latest[a.id],
      state = event?.state || "waiting";
    const station = document.querySelector(`.station[data-agent=${a.id}]`);
    station.classList.toggle("selected", selected === a.id);
    station.classList.toggle(
      "working",
      state === "working" || state === "result",
    );
    station.classList.toggle("done", state === "done");
    station.setAttribute("aria-pressed", String(selected === a.id));
    station.querySelector(".state-pin").textContent =
      state === "done"
        ? "✓"
        : state === "working" || state === "result"
          ? "••"
          : "·";
    const step = document.querySelector(`.track-step[data-agent=${a.id}]`);
    step.classList.toggle("done", state === "done");
    step.classList.toggle("working", state === "working" || state === "result");
    step.querySelector(".track-icon").textContent =
      state === "done" ? "✓" : state === "waiting" ? "·" : "•";
  }
}

function renderProfile() {
  const a = agents.find((x) => x.id === selected),
    event = latest[selected];
  $("profileAvatar").innerHTML = character(a, false);
  $("profileAvatar").style.background = a.bg;
  $("agentName").textContent = a.name;
  $("agentRole").textContent = a.role;
  $("agentTitle").textContent = event
    ? "What I’m working on"
    : "Meet your investigators";
  $("agentDescription").textContent = a.description;
  if (runConfig?.input_type === "uploaded" && !runConfig.retrain) {
    const descriptions = {
      experiment_agent:
        "I evaluate the fitted model exactly as uploaded. No training is performed in evaluation-only mode.",
      repair_agent:
        "I propose changes based on the supplied data. Repairs are not executed in evaluation-only mode.",
      verification_agent:
        "I repeat inference and review the evidence. Original training and repair correctness remain unverified.",
    };
    if (descriptions[a.id])
      $("agentDescription").textContent = descriptions[a.id];
  }
  $("agentStatus").textContent = !event
    ? "On standby"
    : event.state === "done"
      ? "Work complete"
      : "Working";
  $("noteHeading").textContent = event
    ? "FROM THE ACTUAL RUN"
    : "MY ASSIGNMENT";
  let message = event?.message || a.assignment;
  const data = event?.data || {};
  if (data.findings) {
    if (!data.findings.length)
      message =
        a.id === "data_detective"
          ? "I found no copied records between training and testing."
          : "No feature is declared unavailable, and no single feature predicts the label suspiciously well.";
    else message = data.findings.map(describeFinding).join(" ");
  }
  $("agentStatus").textContent =
    replaying && event
      ? event.state === "done"
        ? "Recorded: complete"
        : "Recorded: working"
      : $("agentStatus").textContent;
  $("agentMessage").textContent = message;
  $("agentEvidence").replaceChildren();
  if (data.experiment) {
    const m = data.experiment.metrics;
    $("agentEvidence").append(
      element(
        "div",
        "evidence-detail",
        `${experimentNames[data.experiment.name]}: ${percentage(m.accuracy)} accuracy · ${m.training_rows} training rows · ${m.feature_count} features.`,
      ),
    );
  }
  if (data.verification) {
    const list = element("ul", "check-list");
    for (const [key, passed] of Object.entries(data.verification.checks)) {
      const li = element("li");
      li.append(
        element("span", "", passed ? "✓" : "✕"),
        document.createTextNode(checkNames[key] || key),
      );
      list.append(li);
    }
    $("agentEvidence").append(list);
  }
  if (data.proposal)
    $("agentEvidence").append(
      element(
        "div",
        "evidence-detail",
        data.proposal.length
          ? data.proposal.join(". ")
          : "No repair proposed for the supported flaw types.",
      ),
    );
}

function describeFinding(finding) {
  const e = finding.evidence;
  if (finding.code === "train_test_overlap")
    return e.removable
      ? `I found ${e.training_rows} training rows that match test rows. Let’s test how much this affects the score.`
      : `${e.training_rows} training rows match test rows, more than chance (${percentage(e.chance_rate)}) explains. Identical rows are common in this data, so only record IDs can separate copies.`;
  if (finding.code === "unavailable_features")
    return `The metadata says ${e.features.join(", ")} is unavailable at prediction time. This input should be removed.`;
  if (finding.code === "suspected_target_proxy")
    return `${Object.keys(e.features).join(", ")} predicts the label almost perfectly on its own. That looks like a leak, but only a person can confirm it.`;
  if (finding.code === "optimistic_test_score")
    return `The test score (${percentage(e.test_balanced_accuracy)}) is well above cross-validation on training data (${percentage(e.cv_balanced_accuracy)}).`;
  return finding.explanation;
}

function renderScores() {
  $("scoreCards").replaceChildren();
  const names = ["baseline", "remove_overlap", "drop_unavailable", "repaired"];
  if (displayedExperiments.drop_suspected_proxies)
    names.splice(3, 0, "drop_suspected_proxies");
  if (displayedExperiments.uploaded || report?.input_type === "uploaded")
    names.unshift("uploaded");
  $("scoreCards").classList.toggle("has-upload", names.length === 5);
  $("scoreCards").classList.toggle("count-6", names.length === 6);
  for (const name of names) {
    const exp = displayedExperiments[name];
    const card = element(
      "article",
      `score-card${name === "repaired" ? " final" : ""}`,
    );
    const label = element(
      "div",
      "score-label",
      name === "baseline" &&
        (report?.input_type === "uploaded" ||
          runConfig?.input_type === "uploaded")
        ? "Refit baseline"
        : experimentNames[name],
    );
    if (name === "repaired" && exp)
      label.append(element("span", "", "REPAIRED"));
    card.append(label);
    const value = element(
      "div",
      "score-value",
      exp ? percentage(exp.metrics.accuracy) : "—",
    );
    value.append(element("small", "", "accuracy"));
    card.append(value);
    const bar = element("div", "score-bar");
    const fill = element("i");
    fill.style.width = exp ? percentage(exp.metrics.accuracy) : "0%";
    bar.append(fill);
    card.append(bar);
    let foot = "Waiting for this experiment";
    if (exp)
      foot = `Balanced: ${percentage(exp.metrics.balanced_accuracy)}${
        exp.metrics.balanced_accuracy_ci95
          ? ` (95% CI ${exp.metrics.balanced_accuracy_ci95.map(percentage).join("–")})`
          : ""
      } · F1: ${exp.metrics.f1.toFixed(3)}`;
    else if (report && !running && !replaying)
      foot =
        report.verification.status === "evaluation_only"
          ? "Not run · evaluation only"
          : "Not needed for this case";
    card.append(element("p", "score-foot", foot));
    $("scoreCards").append(card);
  }
}
function addJournal(event) {
  if ($("journal").querySelector(".empty-log")) $("journal").replaceChildren();
  const a = agents.find((x) => x.id === event.agent);
  const li = element("li");
  li.append(
    element("span", "event-number", String(event.sequence || "")),
    element("strong", "", a ? `${a.name} · ${a.short}` : "DataCourt"),
    element("span", "event-message", event.message),
  );
  $("journal").append(li);
  $("eventCount").textContent = `${$("journal").children.length} events`;
}
function showEvent(event) {
  if (event.state === "error") throw new Error(event.message);
  if (event.agent !== "office") {
    latest[event.agent] = event;
    if (follow) selected = event.agent;
  }
  if (event.data.experiment)
    displayedExperiments[event.data.experiment.name] = event.data.experiment;
  if (event.state === "done") {
    const station = document.querySelector(
      `.station[data-agent="${event.agent}"]`,
    );
    if (station) {
      station.classList.remove("handoff-walk");
      void station.offsetWidth;
      station.classList.add("handoff-walk");
      setTimeout(() => station.classList.remove("handoff-walk"), 1100);
    }
    $("handoff").classList.remove("delivering");
    void $("handoff").offsetWidth;
    $("handoff").classList.add("delivering");
  }
  if (event.state === "complete") finishPresentation(event.data.report);
  addJournal(event);
  renderStations();
  renderProfile();
  renderScores();
}
function finishPresentation(value) {
  if (value.verification.status === "evaluation_only") {
    $("caseFolder").firstChild.textContent = "i";
    $("conclusion").querySelector("p").textContent =
      `Your fitted model scored ${percentage(value.experiments[0].metrics.accuracy)} on your test CSV. ${value.findings.length} supported structural flaw(s) found in the supplied data. Repairs were proposed only; original training provenance and repair correctness were not verified.`;
    return;
  }
  const status = value.verification.status;
  $("caseFolder").firstChild.textContent =
    status === "passed" ? "✓" : status === "needs_review" ? "?" : "!";
  const before = value.experiments[0].metrics.accuracy,
    after = value.experiments.at(-1).metrics.accuracy;
  let summary = value.findings.length
    ? `The team found ${value.findings.length} issue${value.findings.length === 1 ? "" : "s"}. Accuracy changed from ${percentage(before)} to ${percentage(after)} after repair. `
    : value.input_type === "uploaded"
      ? "No supported flaw was detected in your CSVs. "
      : "Clean control: no supported flaw was detected. ";
  summary +=
    status === "passed"
      ? "All seven implemented checks passed. This verifies these specific checks, not every possible ML flaw."
      : status === "needs_review"
        ? `The repair checks passed, but a person needs to decide: ${(value.needs_human_review || []).join(" ")}`
        : "Verification failed. Review the notebook before relying on the repair.";
  $("conclusion").querySelector("p").textContent = summary;
  if (value.input_type === "uploaded")
    $("conclusion").querySelector("p").textContent +=
      " Intervention comparisons use the refit baseline; uploaded-model performance is shown separately. Original training provenance remains unverified.";
}
function resetDisplay() {
  latest = {};
  displayedExperiments = {};
  selected = agents[0].id;
  $("journal").replaceChildren(
    element(
      "li",
      "empty-log",
      replaying
        ? "Opening the recorded case file…"
        : "The team is opening the case file…",
    ),
  );
  $("eventCount").textContent = "No events yet";
  $("caseFolder").firstChild.textContent = "?";
  $("conclusion").querySelector("p").textContent = replaying
    ? "You’re stepping through recorded evidence from a completed run. No new experiments are running."
    : "The team is gathering evidence. Scores will appear after each experiment actually runs.";
  renderStations();
  renderProfile();
  renderScores();
}
function setRunState(text, style) {
  $("runState").textContent = text;
  $("runState").className = `run-state ${style || ""}`;
}
function setRunning(value) {
  running = value;
  for (const id of [
    "inputMode",
    "openUploadButton",
    "openDemoButton",
    "scenario",
    "model",
    "seed",
    "modelFile",
    "trainFile",
    "testFile",
    "targetColumn",
    "unavailableColumns",
    "refitUploaded",
  ])
    $(id).disabled = value;
  $("runButton").disabled = value;
  $("uploadRunButton").disabled = value;
  $("uploadRunButton").textContent = value
    ? "Team is investigating…"
    : "Run my model";
  $("runButton").textContent = value
    ? "Team is investigating…"
    : "Run investigation";
  $("replayButton").disabled = value || !report;
  $("downloadButton").disabled = value || !report;
  $("stepButton").disabled = value || !report;
}
function clearReplay() {
  clearTimeout(timer);
  timer = null;
  replaying = false;
  $("liveButton").hidden = true;
  $("replayButton").textContent = "Replay walkthrough";
}

$("runForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (running || !$("runForm").reportValidity()) return;
  clearReplay();
  setError("");
  report = null;
  events = [];
  runConfig = {
    scenario: $("scenario").value,
    model: $("model").value,
    seed: Number($("seed").value),
  };
  follow = true;
  renderFollow();
  resetDisplay();
  setRunning(true);
  setRunState("Investigation running", "running");
  $("playbackLabel").firstChild.textContent = "Live execution";
  $("playbackHint").textContent =
    "Events arrive from the Python agents as they work.";
  try {
    if ($("inputMode").value === "upload") {
      const modelFile = $("modelFile").files[0],
        trainFile = $("trainFile").files[0],
        testFile = $("testFile").files[0];
      if (!modelFile || !trainFile || !testFile)
        throw new Error(
          "Choose a .skops model, a training CSV and a test CSV.",
        );
      if (
        modelFile.size > 10 * 1024 * 1024 ||
        trainFile.size > 2 * 1024 * 1024 ||
        testFile.size > 2 * 1024 * 1024
      )
        throw new Error(
          "File limits: 10 MB for the model and 2 MB for each CSV.",
        );
      const encoded = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",")[1]);
        reader.onerror = () =>
          reject(new Error("Could not read the model file."));
        reader.readAsDataURL(modelFile);
      });
      runConfig = {
        model_name: modelFile.name,
        model_base64: encoded,
        train_csv: await trainFile.text(),
        test_csv: await testFile.text(),
        target: $("targetColumn").value.trim(),
        unavailable_features: $("unavailableColumns")
          .value.split(/\r?\n/)
          .map((x) => x.trim())
          .filter(Boolean),
        seed: Number($("seed").value),
        retrain: $("refitUploaded").checked,
      };
    }
    document.querySelector(".workspace").scrollIntoView({
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth",
      block: "start",
    });
    const response = await fetch(
      $("inputMode").value === "upload" ? "/api/upload-run" : "/api/run",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(runConfig),
      },
    );
    if (runConfig.model_base64)
      runConfig = {
        input_type: "uploaded",
        retrain: runConfig.retrain,
        seed: runConfig.seed,
      };
    if (!response.ok) {
      const failure = await response.json();
      throw new Error(failure.error || "The run could not start.");
    }
    const reader = response.body.getReader(),
      decoder = new TextDecoder();
    let buffer = "";
    function consume(line) {
      if (!line.trim()) return;
      const e = JSON.parse(line);
      events.push(e);
      if (e.state === "complete") report = e.data.report;
      showEvent(e);
    }
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) consume(line);
    }
    buffer += decoder.decode();
    if (buffer.trim()) consume(buffer);
    if (!report)
      throw new Error(
        "The connection ended before verification finished. Run the case again.",
      );
    setRunState("Investigation complete", "complete");
    $("playbackHint").textContent =
      "Replay slowly or step through the recorded evidence.";
    renderScores();
  } catch (error) {
    setError(error.message);
    $("error").scrollIntoView({ block: "center" });
    setRunState("Run interrupted");
    for (const a of agents) {
      if (latest[a.id]?.state === "working" || latest[a.id]?.state === "result")
        delete latest[a.id];
    }
    renderStations();
  } finally {
    setRunning(false);
    renderScores();
    if (report && $("autoWalkthrough").checked) startReplay(true);
  }
});

function replayTick() {
  if (replayIndex >= events.length) {
    clearTimeout(timer);
    timer = null;
    $("replayButton").textContent = "Replay again";
    $("stepButton").disabled = true;
    setRunState("Walkthrough complete", "replay");
    $("playbackHint").textContent = "Recorded evidence from the completed run.";
    return;
  }
  showEvent(events[replayIndex++]);
  $("playbackHint").textContent =
    `Recorded event ${replayIndex} of ${events.length} · no new training is running.`;
  if (timer !== null) timer = setTimeout(replayTick, 1100);
}
function startReplay(auto) {
  clearReplay();
  replaying = true;
  replayIndex = 0;
  follow = true;
  renderFollow();
  resetDisplay();
  $("liveButton").hidden = false;
  $("stepButton").disabled = false;
  $("playbackLabel").firstChild.textContent = "Evidence replay";
  setRunState("Recorded walkthrough", "replay");
  $("replayButton").textContent = auto ? "Pause replay" : "Play replay";
  timer = auto ? setTimeout(replayTick, 0) : null;
  if (!auto) replayTick();
}
$("replayButton").addEventListener("click", () => {
  if (!report || running) return;
  if (!replaying || replayIndex >= events.length) {
    startReplay(true);
    return;
  }
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
    $("replayButton").textContent = "Play replay";
  } else {
    $("replayButton").textContent = "Pause replay";
    timer = setTimeout(replayTick, 0);
  }
});
$("stepButton").addEventListener("click", () => {
  if (!report || running) return;
  if (!replaying) {
    startReplay(false);
    return;
  }
  clearTimeout(timer);
  timer = null;
  $("replayButton").textContent = "Play replay";
  replayTick();
});
$("liveButton").addEventListener("click", () => {
  clearReplay();
  resetDisplay();
  for (const e of events) showEvent(e);
  setRunState("Investigation complete", "complete");
  $("playbackLabel").firstChild.textContent = "Completed run";
  $("playbackHint").textContent =
    "All evidence from the most recent real Python run.";
  $("stepButton").disabled = false;
});
$("followButton").addEventListener("click", () => {
  follow = !follow;
  renderFollow();
  if (follow) {
    const active = Object.entries(latest).sort(
      (a, b) => b[1].sequence - a[1].sequence,
    )[0];
    if (active) selected = active[0];
    renderProfile();
    renderStations();
  }
});
$("downloadButton").addEventListener("click", () => {
  if (!report) return;
  const blob = new Blob([JSON.stringify(report, null, 2) + "\n"], {
    type: "application/json",
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `datacourt-${report.case}-${report.model}-seed-${report.seed}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
$("guideButton").addEventListener("click", () => $("guide").showModal());
$("closeGuide").addEventListener("click", () => $("guide").close());
$("guideReady").addEventListener("click", () => $("guide").close());
renderStations();
renderProfile();
renderScores();
fetch("/api/health")
  .then((response) => {
    if (!response.ok) throw new Error();
    return response.json();
  })
  .then((health) => {
    $("runtimeVersion").textContent =
      health.sklearn_version || "see your Python environment";
    $("connection").textContent = "Python engine connected";
    $("runButton").disabled = false;
    $("uploadRunButton").disabled = false;
  })
  .catch(() => {
    $("connection").textContent = "Engine disconnected";
    setError(
      "The Python engine is unavailable. Restart DataCourt and reload this page.",
    );
  });

function showInputMode(scroll = false) {
  const upload = $("inputMode").value === "upload";
  $("uploadPanel").hidden = !upload;
  $("scenario").closest("label").hidden = upload;
  $("model").closest("label").hidden = upload;
  $("caseNote").hidden = upload;
  $("openUploadButton").setAttribute("aria-pressed", String(upload));
  $("openDemoButton").setAttribute("aria-pressed", String(!upload));
  history.replaceState(null, "", upload ? "#upload" : location.pathname);
  if (scroll)
    (upload ? $("uploadPanel") : $("runForm")).scrollIntoView({
      block: "start",
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "auto"
        : "smooth",
    });
}
$("inputMode").addEventListener("change", () => showInputMode());
$("openUploadButton").addEventListener("click", () => {
  $("inputMode").value = "upload";
  showInputMode(true);
});
$("openDemoButton").addEventListener("click", () => {
  $("inputMode").value = "demo";
  showInputMode(true);
});
window.addEventListener("hashchange", () => {
  $("inputMode").value = location.hash === "#upload" ? "upload" : "demo";
  showInputMode(true);
});
$("inputMode").value = location.hash === "#upload" ? "upload" : "demo";
showInputMode(location.hash === "#upload");
$("characterMotion").addEventListener("change", () =>
  $("office").classList.toggle("motion-off", !$("characterMotion").checked),
);
for (const id of ["modelFile", "trainFile", "testFile"])
  $(id).addEventListener("change", () => {
    const chosen = ["modelFile", "trainFile", "testFile"]
      .map((key) => $(key).files[0]?.name)
      .filter(Boolean);
    $("uploadSummary").textContent = chosen.length
      ? `${chosen.length}/3 files selected: ${chosen.join(" · ")}`
      : "Choose your three files, then use Run investigation above.";
  });
