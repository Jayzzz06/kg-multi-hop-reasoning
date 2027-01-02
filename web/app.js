// 知识图谱多跳推理演示：前端逻辑（无框架）
const CX = 520, CY = 390;
const TYPE_R = { 疾病: 130, 概念: 270, 药物: 320, 科室: 290, 症状: 350 };
const TYPE_COLOR = { 疾病: "#b4533a", 症状: "#3d7ea6", 药物: "#5c8a56", 科室: "#8a6aa8", 概念: "#8b93a1" };
const TYPE_ORDER = ["疾病", "概念", "药物", "科室", "症状"];

let DATA = null;
let ALGO = "astar";
let pos = {};

async function boot() {
  DATA = await (await fetch("/api/graph")).json();
  layout();
  fillSelects();
  buildCases();
  buildRules();
  drawGraph();
  document.getElementById("run").onclick = () => runSearch();
  const lab = document.getElementById("showLabels");
  if (lab) lab.onchange = () => document.getElementById("graph").classList.toggle("show-labels", lab.checked);
  document.querySelectorAll(".algos button").forEach(b => {
    b.onclick = () => {
      ALGO = b.dataset.algo;
      document.querySelectorAll(".algos button").forEach(x => x.classList.toggle("active", x === b));
      runSearch();
    };
  });
  // 默认演示：流涕 -> 急性支气管炎，A*；也支持 ?start=&goal=&algo=&labels=1
  const q = new URLSearchParams(location.search);
  document.getElementById("start").value = q.get("start") || "流涕";
  document.getElementById("goal").value = q.get("goal") || "急性支气管炎";
  if (q.get("algo")) {
    ALGO = q.get("algo");
    document.querySelectorAll(".algos button").forEach(x => x.classList.toggle("active", x.dataset.algo === ALGO));
  }
  if (q.get("labels") === "1") {
    document.getElementById("showLabels").checked = true;
    document.getElementById("graph").classList.add("show-labels");
  }
  runSearch();
}

function layout() {
  const groups = {};
  TYPE_ORDER.forEach(t => groups[t] = []);
  DATA.nodes.forEach(n => groups[n.type].push(n.id));

  // 疾病在内圈均分；概念、药物、科室、症状按扇区放在外圈
  const sectors = {
    疾病: [-90, 360, 130],
    概念: [180, 120, 270],
    药物: [300, 60, 320],
    科室: [0, 35, 290],
    症状: [40, 140, 350]
  };
  TYPE_ORDER.forEach(t => {
    const arr = groups[t];
    const [startDeg, span, r] = sectors[t];
    arr.forEach((id, i) => {
      const deg = t === "疾病" ? startDeg + i * (360 / arr.length) : startDeg + (arr.length === 1 ? 0 : i * span / (arr.length - 1));
      const a = deg * Math.PI / 180;
      pos[id] = { x: CX + r * Math.cos(a), y: CY + r * Math.sin(a), deg, r, type: t };
    });
  });
}

function fillSelects() {
  [["start", "流涕"], ["goal", "急性支气管炎"]].forEach(([id]) => {
    const sel = document.getElementById(id);
    sel.innerHTML = "";
    TYPE_ORDER.forEach(t => {
      const og = document.createElement("optgroup");
      og.label = t;
      DATA.nodes.filter(n => n.type === t).forEach(n => {
        const op = document.createElement("option");
        op.value = n.id;
        op.textContent = n.id;
        og.appendChild(op);
      });
      sel.appendChild(og);
    });
  });
}

const CASES = [
  ["2 跳：流涕 → 急性支气管炎", "流涕", "急性支气管炎"],
  ["3 跳：乏力 → 胸痛", "乏力", "胸痛"],
  ["6 跳：咳嗽 → 咯血", "咳嗽", "咯血"],
];

function buildCases() {
  const box = document.getElementById("cases");
  box.innerHTML = "";
  CASES.forEach(([label, s, g]) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.onclick = () => {
      document.getElementById("start").value = s;
      document.getElementById("goal").value = g;
      runSearch();
    };
    box.appendChild(b);
  });
}

function buildRules() {
  const box = document.getElementById("ruleList");
  box.innerHTML = "";
  DATA.rules.forEach(rule => {
    const b = document.createElement("button");
    b.textContent = `${[...rule.if].join("+")} → ${rule.then}`;
    b.onclick = () => {
      const syms = rule.if;
      const first = syms[0];
      document.getElementById("start").value = first;
      document.getElementById("goal").value = rule.then;
      // 这里直接把整条规则的前件当作已知症状，全部命中；得分 = 命中比例 × CF
      const matched = syms.length;
      const score = matched / syms.length * rule.cf;
      document.getElementById("ruleResult").textContent =
        `前件 ${matched}/${syms.length} 个症状命中，规则 CF = ${rule.cf}，得分 ${score.toFixed(2)}；候选疾病：${rule.then}`;
      runSearch(true);
    };
    box.appendChild(b);
  });
}

function drawGraph() {
  const svg = document.getElementById("graph");
  svg.innerHTML = "";

  // 边
  const edgeLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
  DATA.edges.forEach(e => {
    const a = pos[e.source], b = pos[e.target];
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", a.x); line.setAttribute("y1", a.y);
    line.setAttribute("x2", b.x); line.setAttribute("y2", b.y);
    line.setAttribute("class", "edge");
    edgeLayer.appendChild(line);
  });
  svg.appendChild(edgeLayer);

  const labelLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
  labelLayer.setAttribute("id", "edgeLabels");
  svg.appendChild(labelLayer);

  // 节点
  const nodeLayer = document.createElementNS("http://www.w3.org/2000/svg", "g");
  TYPE_ORDER.forEach(t => {
    DATA.nodes.filter(n => n.type === t).forEach(n => {
      const p = pos[n.id];
      const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
      g.setAttribute("class", "node");
      g.dataset.id = n.id;

      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("cx", p.x); c.setAttribute("cy", p.y);
      c.setAttribute("r", t === "疾病" ? 9 : (t === "概念" ? 7.5 : 5.5));
      c.setAttribute("fill", TYPE_COLOR[t]);
      g.appendChild(c);

      const tip = document.createElementNS("http://www.w3.org/2000/svg", "title");
      tip.textContent = n.id;
      g.appendChild(tip);

      const tx = document.createElementNS("http://www.w3.org/2000/svg", "text");
      const a = p.deg * Math.PI / 180;
      const off = (t === "疾病" ? 14 : 11);
      let anchor = "middle";
      if (Math.abs(Math.cos(a)) > 0.35) anchor = Math.cos(a) > 0 ? "start" : "end";
      const x = p.x + off * Math.cos(a);
      const y = p.y + off * Math.sin(a) + 3.5;
      tx.setAttribute("x", x); tx.setAttribute("y", y);
      tx.setAttribute("text-anchor", anchor);
      tx.textContent = n.id;
      g.appendChild(tx);

      if (!["疾病", "概念"].includes(t)) g.classList.add("no-label");
      g.onclick = () => onNodeClick(n.id);
      nodeLayer.appendChild(g);
    });
  });
  svg.appendChild(nodeLayer);
}

let pick = "start";
function onNodeClick(id) {
  if (pick === "start") {
    document.getElementById("start").value = id;
    pick = "goal";
  } else {
    document.getElementById("goal").value = id;
    pick = "start";
  }
  runSearch();
}

async function runSearch(keepRule) {
  if (!keepRule) document.getElementById("ruleResult").textContent = "";
  const start = document.getElementById("start").value;
  const goal = document.getElementById("goal").value;
  const url = `/api/search?start=${encodeURIComponent(start)}&goal=${encodeURIComponent(goal)}&algo=${ALGO}`;
  const res = await (await fetch(url)).json();
  renderResult(res);
}

function renderResult(res) {
  const $ = id => document.getElementById(id);
  if (res.error) {
    $("pathBox").innerHTML = '<p class="placeholder">起点或终点不在图谱里。</p>';
    return;
  }
  if (!res.found) {
    $("pathBox").innerHTML = `<p class="placeholder">起点到终点不连通。</p>`;
    return;
  }
  $("m-expanded").textContent = res.expanded;
  $("m-candidates").textContent = res.candidates == null ? "—" : res.candidates;
  $("m-hops").textContent = res.hops;
  $("m-cost").textContent = res.cost.toFixed(1);
  $("m-time").textContent = res.time_ms.toFixed(3);

  // 路径链
  let html = '<div class="chain">';
  res.path.forEach((n, i) => {
    html += `<span class="node">${n}</span>`;
    if (i < res.path_edges.length) {
      html += `<span class="rel">—[${res.path_edges[i].rel}]→</span>`;
    }
  });
  html += "</div>";
  $("pathBox").innerHTML = html;

  if (res.order && res.order.length) {
    $("orderBox").textContent = `扩展顺序（前 24 个）：${res.order.slice(0, 24).join(" → ")}${res.order.length > 24 ? " …" : ""}`;
  } else {
    $("orderBox").textContent = "";
  }

  highlight(res);
}

function highlight(res) {
  const inPath = new Set(res.path);
  const inOrder = new Set(res.order || []);
  document.querySelectorAll(".node").forEach(g => {
    const id = g.dataset.id;
    g.classList.remove("dim", "order", "path", "start", "end");
    if (id === res.start) g.classList.add("start");
    if (id === res.goal) g.classList.add("end");
    if (inPath.has(id)) g.classList.add("path");
    else if (inOrder.has(id)) g.classList.add("order");
    else g.classList.add("dim");
  });

  // 高亮路径边并标关系
  const edgeLayer = document.querySelector("#graph g");
  const lines = edgeLayer.querySelectorAll("line");
  lines.forEach(l => { l.classList.remove("path"); l.classList.add("faded"); });
  const idx = new Map();
  DATA.edges.forEach((e, i) => {
    const key = [e.source, e.target].sort().join("|");
    if (!idx.has(key)) idx.set(key, []);
    idx.get(key).push(i);
  });
  const labelLayer = document.getElementById("edgeLabels");
  labelLayer.innerHTML = "";
  res.path_edges.forEach(pe => {
    const key = [pe.from, pe.to].sort().join("|");
    (idx.get(key) || []).forEach(i => { lines[i].classList.add("path"); lines[i].classList.remove("faded"); });
    const a = pos[pe.from], b = pos[pe.to];
    const tx = document.createElementNS("http://www.w3.org/2000/svg", "text");
    tx.setAttribute("x", (a.x + b.x) / 2);
    tx.setAttribute("y", (a.y + b.y) / 2 - 5);
    tx.setAttribute("text-anchor", "middle");
    tx.setAttribute("class", "edge-label");
    tx.style.paintOrder = "stroke";
    tx.style.stroke = "#ffffff";
    tx.style.strokeWidth = "3px";
    tx.textContent = pe.rel;
    labelLayer.appendChild(tx);
  });
}

boot();
