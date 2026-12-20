"use strict";

// Presentation notes for the published recording. The CLI and this viewer share the trace.
const notes = [
  ["16,960 entities", "The tool keeps all 16,960 entities. The agent sees a category menu and can choose where to look."],
  ["URL catalog", "The agent opens Media and Content Metadata. A smaller category for digital resources points to the next step."],
  ["Website field", "Opening Digital Resources and URLs reveals the official website field. The agent can now use it in a query."],
  ["Film record", "The tool checks the URL against the entire set. One record matches, and its duration field becomes visible."],
  ["Visual artwork", "The agent checks the type required by the question. The film stays in the result."],
  ["Duration fact", "The agent requests the film’s duration. This step returns a fact whose value can be read separately."],
  ["146 minutes", "The tool exposes the duration and its unit. The question gives its threshold in seconds."],
  ["Compare", "146 minutes equals 8,760 seconds. The comparison with 238.9 seconds returns false."],
  ["Answer: no", "The agent submits the answer supported by the comparison. The graph engine kept the full query results throughout."]
];

async function loadReplay() {
  const find = id => document.getElementById(id);
  const response = await fetch("assets/kqapro-example.json");
  if (!response.ok) throw new Error("Trace unavailable");
  const {question, events} = await response.json();
  if (events.length !== notes.length) throw new Error("Trace length changed");
  find("question").textContent = question;
  const graph = find("graph");
  const progress = find("progress");
  // Map a small excerpt of this validation example to the actions that reveal it.
  const duration = JSON.parse(events[6].evidence.at(-1));
  find("url-value").textContent = events[3].action.args.value;
  find("film-value").textContent = events[3].evidence[1].split('"')[1];
  find("type-value").textContent = events[4].action.args.value;
  find("duration-value").textContent = duration.value + " " + duration.unit + "s";
  function switchView(facts) {
    graph.hidden = facts;
    find("facts-view").hidden = !facts;
    find("steps").setAttribute("aria-pressed", String(!facts));
    find("facts").setAttribute("aria-pressed", String(facts));
  }
  find("steps").onclick = () => switchView(false);
  find("facts").onclick = () => switchView(true);
  const last = events.length - 1;
  let index = 0, timer = null, raw = false;
  const pad = number => String(number).padStart(2, "0");

  function pause() {
    clearInterval(timer);
    timer = null;
    find("play").textContent = "▶ Play";
    find("play").setAttribute("aria-label", "Play steps");
  }

  function jump(to) {
    pause();
    index = Math.max(0, Math.min(to, last));
    render();
  }

  events.forEach((event, i) => {
    const node = document.createElement("button");
    const tick = document.createElement("button");
    node.innerHTML = "<i></i><span></span>";
    node.firstChild.textContent = pad(i + 1);
    tick.textContent = i + 1;
    for (const button of [node, tick]) {
      button.setAttribute("aria-label", "Step " + (i + 1));
      button.onclick = () => jump(i);
    }
    graph.append(node);
    progress.append(tick);
  });

  function render() {
    const event = events[index];
    const preview = find("reveal").checked;
    document.querySelectorAll("[data-at]").forEach(el => {
      const when = Number(el.dataset.at);
      el.setAttribute("class", when === index + 1 ? "current" : when > index + 1 ? "later" : "seen");
      el.style.visibility = preview || when <= index + 1 ? "visible" : "hidden";
    });
    find("index").textContent = "Action " + pad(index + 1) + " / " + pad(events.length);
    find("action").textContent = event.action.name;
    find("explanation").textContent = notes[index][1];
    find("output").textContent = raw ? JSON.stringify(event.action, null, 2) : event.evidence.join("\n");
    find("show-action").setAttribute("aria-pressed", String(raw));
    find("show-evidence").setAttribute("aria-pressed", String(!raw));
    find("prev").disabled = index === 0;
    find("next").textContent = index === last ? "Restart ↺" : "Next →";
    events.forEach((_, i) => {
      const node = graph.children[i];
      node.lastChild.textContent = i <= index || preview ? notes[i][0] : "···";
      for (const button of [node, progress.children[i]]) {
        button.className = i < index ? "seen" : i === index ? "current" : "later";
        button.setAttribute("aria-current", i === index ? "step" : "false");
      }
    });
  }

  find("reveal").onchange = render;
  find("next").onclick = () => jump(index === last ? 0 : index + 1);
  find("prev").onclick = () => jump(index - 1);
  find("show-evidence").onclick = () => { raw = false; render(); };
  find("show-action").onclick = () => { raw = true; render(); };
  find("player").onkeydown = event => {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      jump(index + (event.key === "ArrowLeft" ? -1 : 1));
    }
  };
  find("play").onclick = () => {
    if (timer) return pause();
    if (index === last) jump(0);
    find("play").textContent = "Ⅱ Pause";
    find("play").setAttribute("aria-label", "Pause steps");
    timer = setInterval(() => {
      index += 1;
      render();
      if (index === last) pause();
    }, 3500);
  };
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  render();
  document.querySelectorAll("#player > [hidden]").forEach(el => { el.hidden = false; });
}
loadReplay().catch(() => {
  document.getElementById("question").textContent = "Could not load the trace. Reload the page or open the trace below.";
});
