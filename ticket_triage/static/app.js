"use strict";

// every example is invented
const EXAMPLES = [
  ["Unknown account", "I checked my credit report last week and there is a store account on it that I never opened. I asked the bureau to remove it and they replied that it was verified."],
  ["Collector calls", "A collection agency keeps calling me about a gym bill that I paid in full two years ago. I sent them the receipt and the calls have not stopped."],
  ["Overdraft fee", "My bank charged me an overdraft fee on a day when my paycheck had already arrived. The branch told me the fee stands."],
  ["Card dispute", "I was billed twice for one hotel night. I disputed the second charge with my card company and they closed the case without refunding it."],
  ["Mortgage trouble", "Since my hours were cut I have fallen behind on my home loan. I applied for a payment plan three times and the servicer keeps asking for the same papers."],
];

const NAMES = {
  majority: "Most common labels (reference)",
  A: "Base model, zero-shot",
  B: "Base model, few-shot",
  C: "TF-IDF and logistic regression",
  D: "LoRA fine-tune",
  E: "Quantized model as served",
};
const ORDER = ["majority", "A", "B", "C", "D", "E"];
const PROPORTIONS = [
  ["valid_json", "Valid JSON"],
  ["product_exact", "Product exact"],
  ["issue_exact", "Issue exact"],
  ["both_exact", "Both exact"],
];
const $ = (id) => document.getElementById(id);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key in node) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

// tabs
const tabs = [...document.querySelectorAll('[role="tab"]')];
function show(tab) {
  for (const t of tabs) {
    const on = t === tab;
    t.setAttribute("aria-selected", on);
    t.tabIndex = on ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !on;
  }
  const name = tab.getAttribute("aria-controls");
  history.replaceState(null, "", "#" + name);
  if (name === "results") loadResults();
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => show(tab));
  tab.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    show(next);
  });
});

// backend state
async function checkHealth() {
  let up = false;
  try {
    up = (await fetch("health")).ok;
  } catch {
    up = false;
  }
  $("down").hidden = up;
}
$("recheck").addEventListener("click", checkHealth);

// input
const box = $("narrative");
function count() {
  const full = box.value.length >= box.maxLength ? ". The model reads no more than this." : "";
  $("counter").textContent = `${box.value.length} of ${box.maxLength} characters${full}`;
}
box.addEventListener("input", count);
for (const [title, text] of EXAMPLES) {
  $("examples").append(el("button", {
    type: "button",
    className: "chip-button",
    textContent: title,
    onclick: () => { box.value = text; count(); box.focus(); },
  }));
}
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("form").requestSubmit();
});

// result card
function message(title, text) {
  $("result").replaceChildren(el("div", { className: "arrive" }, el("h2", { textContent: title }), el("p", { textContent: text })));
}

function rawToggle(raw) {
  const pre = el("pre", { textContent: raw, hidden: true, id: "raw" });
  const copy = el("button", { type: "button", className: "quiet", textContent: "Copy", hidden: true });
  const toggle = el("button", { type: "button", className: "quiet", textContent: "Show raw output" });
  toggle.setAttribute("aria-expanded", "false");
  toggle.setAttribute("aria-controls", "raw");
  toggle.onclick = () => {
    pre.hidden = copy.hidden = !pre.hidden;
    toggle.setAttribute("aria-expanded", !pre.hidden);
    toggle.textContent = pre.hidden ? "Show raw output" : "Hide raw output";
  };
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(raw);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copy failed, select the text";
    }
  };
  return el("div", {}, toggle, " ", copy, pre);
}

function showRun(run) {
  const status = el("div", { className: "status" },
    el("span", { className: "badge " + (run.valid ? "ok" : "bad"), textContent: run.valid ? "Valid JSON" : "Invalid output" }),
    el("span", { className: "muted", textContent: `${(run.latency_ms / 1000).toFixed(2)} s` }));
  const field = (name, value) => el("dl", { className: "field" },
    el("dt", { textContent: name }), el("dd", {}, el("span", { className: "label-chip", textContent: value })));
  const body = run.valid
    ? [field("Product", run.product), field("Issue", run.issue)]
    : [el("p", { textContent: "The model did not return the expected JSON, so no labels are shown. Nothing is repaired or retried." })];
  $("result").replaceChildren(el("div", { className: "arrive" }, status, ...body, rawToggle(run.raw)));
}

// recent runs, for this browser session only
function runs() {
  try {
    return JSON.parse(sessionStorage.getItem("runs")) || [];
  } catch {
    return [];
  }
}
function drawRuns() {
  const list = runs();
  $("history").hidden = !list.length;
  $("runs").replaceChildren(...list.map((run) => el("li", {}, el("button", {
    type: "button",
    className: "run",
    onclick: () => { box.value = run.text; count(); showRun(run); },
  },
  el("span", { textContent: run.text }),
  el("span", { className: "muted", textContent: run.valid ? `${run.product}, ${run.issue}` : "Invalid output" })))));
}
function remember(run) {
  try {
    sessionStorage.setItem("runs", JSON.stringify([run, ...runs()].slice(0, 5)));
  } catch {
    // storage is switched off: the page works without history
  }
  drawRuns();
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = box.value.trim();
  if (!text) {
    message("Nothing to triage", "Write a complaint or pick an example first.");
    box.focus();
    return;
  }
  $("go").disabled = true;
  $("result").replaceChildren(
    el("p", { className: "muted", textContent: "Reading the complaint" }),
    el("div", { className: "skeleton short" }), el("div", { className: "skeleton" }), el("div", { className: "skeleton" }));
  try {
    const response = await fetch("triage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ narrative: text }),
    });
    const data = await response.json().catch(() => ({}));
    let run = null;
    if (response.ok) run = { ...data, text, valid: true };
    else if (response.status === 502 && data.detail?.raw !== undefined) run = { ...data.detail, text, valid: false };
    if (run) {
      showRun(run);
      remember(run);
    } else if (response.status === 503) {
      message("The model server is not ready", "Wait a moment and try again.");
      checkHealth();
    } else if (response.status === 422) {
      message("That text was not accepted", "It has to hold some text and be no longer than the limit.");
    } else {
      message("Triage failed", "The server could not handle the request. Try again.");
    }
  } catch {
    message("Could not reach the server", "Check that the app is still running, then try again.");
    checkHealth();
  } finally {
    $("go").disabled = false;
  }
});

// results
const NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}
const pct = (x) => `${(100 * x).toFixed(1)}%`;
// from the counts, so that exact halves round up
const share = (p) => `${(Math.round((1000 * p.count) / p.n) / 10).toFixed(1)}%`;
const points = (x) => `${x > 0 ? "+" : ""}${(100 * x).toFixed(1)}`;

function intervalBar(p) {
  const [low, high] = p.ci95.map((v) => 100 * v);
  const chart = svg("svg", { class: "interval", viewBox: "0 0 100 14", preserveAspectRatio: "none", "aria-hidden": "true" });
  chart.append(
    svg("rect", { class: "track", x: 0, y: 3, width: 100, height: 8 }),
    svg("rect", { class: "value", x: 0, y: 3, width: 100 * p.rate, height: 8 }),
    svg("path", { class: "whisker", d: `M${low} 7H${high}M${low} 2V12M${high} 2V12` }));
  return chart;
}

function cell(label, ...children) {
  return el("td", { "data-label": label }, ...children);
}

function proportionCell(label, p) {
  return cell(label,
    el("span", { className: "num", textContent: `${p.count} of ${p.n}, ${share(p)}` }),
    intervalBar(p),
    el("span", { className: "num muted", textContent: `95% interval ${pct(p.ci95[0])} to ${pct(p.ci95[1])}` }));
}

function scoreTable(title, rows) {
  const head = ["System", ...PROPORTIONS.map(([, label]) => label), "Macro-F1"];
  return el("div", { className: "card" }, el("table", {},
    el("caption", {}, el("h2", { textContent: title })),
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col", textContent: h })))),
    el("tbody", {}, ...rows.map(([key, s]) => el("tr", {},
      el("th", { scope: "row", textContent: NAMES[key] }),
      ...PROPORTIONS.map(([field, label]) => proportionCell(label, s[field])),
      cell("Macro-F1",
        el("span", { className: "num", textContent: `product ${s.product_macro_f1.toFixed(3)}` }),
        el("span", { className: "num", textContent: `issue ${s.issue_macro_f1.toFixed(3)}` })))))));
}

const nameOf = (key) => NAMES[key] || key;

function comparisonText(c) {
  const verdict = { win: "did better than", tie: "did not clearly differ from", loss: "did worse than" }[c.verdict_for_a];
  return `${nameOf(c.a_system)} ${verdict} ${nameOf(c.b_system)} on both labels exact: ` +
    `${c.a.count} of ${c.a.n} against ${c.b.count} of ${c.b.n}. ` +
    `Difference ${points(c.difference)} points, 95% interval ${points(c.bootstrap_ci95[0])} to ${points(c.bootstrap_ci95[1])}. ` +
    `Only the first was right on ${c.only_a_correct}, only the second on ${c.only_b_correct}, exact McNemar p = ${c.mcnemar_p.toPrecision(2)}.`;
}

function reading(systems, comparisons) {
  const lines = [];
  const main = comparisons.find((c) => c.a_system === "D");
  if (main) {
    lines.push({
      win: "Fine-tuning paid off here: it beat the best alternative by the rule fixed before the runs.",
      tie: "Fine-tuning did not clearly beat the best alternative. By the rule fixed before the runs this is a negative result.",
      loss: "Fine-tuning did worse than the best alternative. This is a negative result.",
    }[main.verdict_for_a]);
    const served = comparisons.find((x) => x.a_system === "E" && x.b_system === main.b_system);
    if (main.verdict_for_a === "win" && served && served.verdict_for_a !== "win") {
      lines.push(`The served, quantized model did not keep that gain on the ${served.a.n} complaints it was scored on. A sample that size cannot separate differences of a few points, so this does not show that the gain was lost.`);
    }
  } else if (!["A", "B", "D", "E"].some((k) => systems[k])) {
    lines.push("Only the simple baselines have been run. No language model result exists yet, so nothing here says whether fine-tuning is worth it.");
  } else {
    lines.push("The comparison that decides whether fine-tuning is worth it has not been run yet.");
  }
  const c = systems.C?.test?.both_exact;
  const m = systems.majority?.test?.both_exact;
  if (c && m) {
    lines.push(`The text classifier got both labels right on ${c.count} of ${c.n} complaints (${share(c)}). ` +
      `Always answering the most common labels gets ${m.count} of ${m.n} (${share(m)}).`);
  }
  return lines;
}

function servedCost(e) {
  const parts = [];
  if (e.latency_seconds) parts.push(`Latency per complaint on CPU: median ${e.latency_seconds.p50.toFixed(2)} s, 95th percentile ${e.latency_seconds.p95.toFixed(2)} s, over ${e.latency_seconds.n} requests on ${e.cpu_count} CPU cores.`);
  if (e.server_memory_mb) parts.push(`Model server memory: ${e.server_memory_mb.value} MB (${e.server_memory_mb.kind}), measured with llama.cpp's prompt cache on. The serving setup now turns that cache off.`);
  return parts.length ? el("div", { className: "card" }, el("h2", { textContent: "Cost of serving" }), ...parts.map((t) => el("p", { textContent: t }))) : null;
}

const LIMITATIONS = [
  "Labels are what the consumer picked when filing. Some are wrong or ambiguous, and identical texts sometimes carry different labels.",
  "The test set is de-duplicated, so its class mix differs from the raw database.",
  "Only the first 2000 characters of a complaint are read, by every system.",
  "Complaints are from one country and one time window, and published narratives are not a sample of all consumers.",
  "One training run per setting. The intervals reflect the number of test examples, not variation between runs.",
  "The base model may have seen public complaint text before this project.",
];

function render({ systems, comparisons }) {
  const rows = (part) => ORDER.filter((k) => systems[k]?.[part]).map((k) => [k, systems[k][part]]);
  if (!rows("test").length && !rows("subset").length) {
    return [el("div", { className: "card" },
      el("h2", { textContent: "Results not generated yet" }),
      el("p", { textContent: "This tab fills in from the metrics files once the evaluations have been run." }))];
  }
  const nodes = [el("div", { className: "card callout" },
    el("h2", { textContent: "Honest reading" }),
    ...reading(systems, comparisons).map((t) => el("p", { textContent: t })))];
  if (rows("test").length) {
    nodes.push(scoreTable(`Full test set, ${rows("test")[0][1].n} complaints`, rows("test")));
  }
  if (comparisons.length) {
    nodes.push(el("div", { className: "card callout" }, el("h2", { textContent: "Paired comparisons" }),
      ...comparisons.map((c) => el("p", { textContent: comparisonText(c) }))));
  }
  // the smaller table matters only once the served model has been scored on it
  if (systems.E?.subset) {
    nodes.push(scoreTable(`Fixed subset for the served model, ${systems.E.subset.n} complaints`, rows("subset")));
    nodes.push(servedCost(systems.E));
  }
  const commits = [...new Set(Object.values(systems).map((s) => s.provenance?.eval_plan_commit?.slice(0, 7)).filter(Boolean))];
  nodes.push(el("div", { className: "card" }, el("h2", { textContent: "Limitations" }),
    el("ul", {}, ...LIMITATIONS.map((t) => el("li", { textContent: t }))),
    commits.length ? el("p", { className: "muted", textContent: `Evaluation plan commit ${commits.join(", ")}` }) : null));
  return nodes.filter(Boolean);
}

async function loadResults() {
  try {
    const response = await fetch("api/results");
    if (!response.ok) throw new Error();
    $("report").replaceChildren(...render(await response.json()));
  } catch {
    $("report").replaceChildren(el("div", { className: "card" },
      el("h2", { textContent: "Results could not be loaded" }),
      el("p", { textContent: "Check that the app is still running, then open this tab again." })));
  }
}

const fromHash = () => show(tabs.find((t) => "#" + t.getAttribute("aria-controls") === location.hash) || tabs[0]);
addEventListener("hashchange", fromHash);
fromHash();
drawRuns();
count();
checkHealth();
