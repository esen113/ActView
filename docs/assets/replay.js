"use strict";

function formatEvidence({result, evidence = [], options = {}}) {
  const lines = [];
  if (result) {
    const members = Object.entries(result.members);
    lines.push(result.id + " · " + members.length + (members.length === 1 ? " entity" : " entities"));
    for (const [id, label] of members) lines.push(id + "   " + label);
  }
  lines.push(...evidence);
  for (const [label, detail] of Object.entries(options)) lines.push(label + " · " + detail);
  return lines.join("\n");
}

async function loadReplay() {
  const find = id => document.getElementById(id);
  const response = await fetch(find("trace").href);
  if (!response.ok) throw new Error("Trace unavailable");
  const {question, events} = await response.json();
  find("question").textContent = question;
  const graph = find("graph");
  const progress = find("progress");
  const merge = events.findIndex(e => e.action.name === "Intersect");
  const intersection = events[merge];
  const shared = find("shared");
  shared.onclick = () => jump(merge);
  shared.setAttribute("aria-label", "Go to intersection at step " + (merge + 1));

  // Follow the recorded set references so the diagram and the inspector agree.
  const producer = id => events.find(e => e.result?.id === id);
  const branches = intersection.action.args.sets.map(id => {
    const hop = producer(id);
    const origin = producer(hop.action.args.from_set);
    const card = document.createElement("div");
    card.innerHTML = "<h4></h4><div></div><ul></ul>";
    card.querySelector("h4").textContent = origin.label;
    find("branches").append(card);
    return {card, origin, hop};
  });

  function renderSets(preview) {
    const visible = preview ? events : events.slice(0, index + 1);
    const merged = visible.includes(intersection);
    for (const {card, origin, hop} of branches) {
      const current = visible.filter(e => e === origin || e.action.args.from_set === origin.result.id).at(-1);
      card.className = !current || index < events.indexOf(origin) ? "later"
        : index <= events.indexOf(hop) ? "current" : "seen";
      const list = card.querySelector("ul");
      list.replaceChildren();
      const caption = card.querySelector("div");
      const ready = visible.includes(hop);
      list.className = ready ? "members" : "options";
      const rows = ready ? Object.entries(hop.result.members)
        : Object.keys(current?.options || {}).map(label => [null, label]);
      caption.textContent = ready ? hop.result.id + " · " + hop.label + " (" + rows.length + ")"
        : current?.stage || "Waiting for query";
      for (const [id, label] of rows) {
        const item = document.createElement("li");
        item.textContent = label;
        if (merged && Object.hasOwn(intersection.result.members, id)) item.className = "match";
        list.append(item);
      }
    }
    shared.className = index < merge ? "later" : index === merge ? "current" : "seen";
    shared.textContent = merged
      ? intersection.action.args.sets.join(" ∩ ") + " = " + Object.values(intersection.result.members).join(", ")
      : "See intersection at step " + (merge + 1) + " →";
  }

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
    renderSets(preview);
    find("index").textContent = "Action " + pad(index + 1) + " / " + pad(events.length);
    find("action").textContent = event.action.name;
    find("explanation").textContent = event.explanation;
    find("output").textContent = raw ? JSON.stringify(event.action, null, 2) : formatEvidence(event);
    find("show-action").setAttribute("aria-pressed", String(raw));
    find("show-evidence").setAttribute("aria-pressed", String(!raw));
    find("prev").disabled = index === 0;
    find("next").textContent = index === last ? "Restart ↺" : "Next →";
    events.forEach((_, i) => {
      const node = graph.children[i];
      node.lastChild.textContent = i <= index || preview ? events[i].label : "···";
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
