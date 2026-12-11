/* Standalone CIR & PinPoint Visual Analytics Studio Frontend */

const state = {
  datasets: [],
  runs: [],
  datasetId: "",
  runA: "",
  runB: "",
  overview: null,
  runSummary: null,
  activeSliceDim: "query_category",
  queriesPage: { offset: 0, limit: 40, total: 0, items: [] },
  selectedQueryId: null,
  selectedDetail: null,
  gtTab: "positives",
  paraOffset: 0,
  paraLimit: 15,
  corpusOffset: 0,
  corpusLimit: 48,
};

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 4) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));

async function api(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const j = await res.json(); msg = j.detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}

/* ---------- INITIALIZATION ---------- */
async function init() {
  const [dsData, runsData] = await Promise.all([api("/api/datasets"), api("/api/runs")]);
  state.datasets = dsData.datasets || [];
  state.runs = runsData.runs || [];

  const dsSel = $("datasetSelect");
  const upSel = $("uploadDatasetSelect");
  const regSel = $("regDatasetSelect");
  [dsSel, upSel, regSel].forEach((sel) => {
    sel.innerHTML = state.datasets
      .map((d) => `<option value="${esc(d.dataset_id)}">${esc(d.label)}</option>`)
      .join("");
  });

  // Prefer pinpoint if available, else cirr-val, else first dataset
  const preferred = state.datasets.find((d) => d.dataset_id === "pinpoint")
    || state.datasets.find((d) => d.dataset_id === "cirr-val")
    || state.datasets[0];
  if (preferred) {
    state.datasetId = preferred.dataset_id;
    dsSel.value = state.datasetId;
  }

  bindEvents();
  await onDatasetChanged();
}

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("themeToggle").addEventListener("click", () => {
    const html = document.documentElement;
    html.dataset.theme = html.dataset.theme === "dark" ? "light" : "dark";
  });

  $("datasetSelect").addEventListener("change", async (e) => {
    state.datasetId = e.target.value;
    state.queriesPage.offset = 0;
    state.paraOffset = 0;
    state.corpusOffset = 0;
    state.selectedQueryId = null;
    await onDatasetChanged();
  });

  $("runASelect").addEventListener("change", async (e) => {
    state.runA = e.target.value;
    state.queriesPage.offset = 0;
    await onRunAChanged();
  });

  $("runBSelect").addEventListener("change", (e) => {
    state.runB = e.target.value;
  });

  $("exportMdBtn").addEventListener("click", () => {
    if (!state.runA) return alert("Select Run A first.");
    const url = `/api/export/markdown?dataset_id=${encodeURIComponent(state.datasetId)}&run_a=${encodeURIComponent(state.runA)}&run_b=${encodeURIComponent(state.runB || "")}`;
    window.open(url, "_blank");
  });

  $("toggleDiagBtn").addEventListener("click", () => {
    $("diagJson").classList.toggle("hidden");
  });

  // Inspector filters
  ["filterOutcome", "sortSelect", "filterCategory", "filterModality", "filterSyntax", "filterNegation", "filterSkinTone", "filterLength"].forEach((id) => {
    $(id).addEventListener("change", () => {
      state.queriesPage.offset = 0;
      loadQueries();
    });
  });

  let searchTimer = null;
  $("searchInput").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.queriesPage.offset = 0;
      loadQueries();
    }, 240);
  });

  $("prevPageBtn").addEventListener("click", () => {
    if (state.queriesPage.offset > 0) {
      state.queriesPage.offset = Math.max(0, state.queriesPage.offset - state.queriesPage.limit);
      loadQueries();
    }
  });
  $("nextPageBtn").addEventListener("click", () => {
    if (state.queriesPage.offset + state.queriesPage.limit < state.queriesPage.total) {
      state.queriesPage.offset += state.queriesPage.limit;
      loadQueries();
    }
  });

  document.querySelectorAll("[data-gt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-gt]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.gtTab = btn.dataset.gt;
      renderGtStrip();
    });
  });

  // Compare
  $("runCompareBtn").addEventListener("click", runComparison);

  // Paraphrases
  $("paraSort").addEventListener("change", () => { state.paraOffset = 0; loadParaphrases(); });
  $("paraSearch").addEventListener("input", () => { state.paraOffset = 0; loadParaphrases(); });
  $("paraPrevBtn").addEventListener("click", () => {
    if (state.paraOffset > 0) { state.paraOffset = Math.max(0, state.paraOffset - state.paraLimit); loadParaphrases(); }
  });
  $("paraNextBtn").addEventListener("click", () => {
    state.paraOffset += state.paraLimit; loadParaphrases();
  });

  // Corpus
  $("corpusSearch").addEventListener("input", () => { state.corpusOffset = 0; loadCorpus(); });
  $("corpusPrevBtn").addEventListener("click", () => {
    if (state.corpusOffset > 0) { state.corpusOffset = Math.max(0, state.corpusOffset - state.corpusLimit); loadCorpus(); }
  });
  $("corpusNextBtn").addEventListener("click", () => {
    state.corpusOffset += state.corpusLimit; loadCorpus();
  });

  // Upload & Register forms
  $("uploadRunForm").addEventListener("submit", handleUploadRun);
  $("registerRunForm").addEventListener("submit", handleRegisterRun);

  // Lightbox
  $("modalClose").addEventListener("click", closeModal);
  $("modalBackdrop").addEventListener("click", closeModal);

  // Keyboard shortcuts
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") return closeModal();
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    if (e.key === "/") {
      e.preventDefault();
      switchTab("inspector");
      $("searchInput").focus();
    } else if (e.key === "j" || e.key === "J") {
      stepQuery(1);
    } else if (e.key === "k" || e.key === "K") {
      stepQuery(-1);
    }
  });
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "paraphrases") loadParaphrases();
  if (tabName === "custom") loadCorpus();
}

/* ---------- DATASET & RUN SELECTION ---------- */
async function onDatasetChanged() {
  if (!state.datasetId) return;
  const [overview, runsData] = await Promise.all([
    api(`/api/datasets/${encodeURIComponent(state.datasetId)}/overview`),
    api(`/api/runs?dataset_id=${encodeURIComponent(state.datasetId)}`),
  ]);
  state.overview = overview;
  const dsRuns = runsData.runs || [];

  populateRunSelectors(dsRuns);
  populateFilterDropdowns(overview.facets || {});
  renderCompliance(overview);
  renderDatasetOverview(overview);

  await onRunAChanged();
  await loadQueries();
}

function populateRunSelectors(dsRuns) {
  const byGroup = new Map();
  for (const r of dsRuns) {
    if (!byGroup.has(r.group)) byGroup.set(r.group, []);
    byGroup.get(r.group).push(r);
  }
  const buildOpts = (includeEmpty) => {
    let html = includeEmpty ? '<option value="">— None —</option>' : "";
    for (const [grp, items] of byGroup.entries()) {
      html += `<optgroup label="${esc(grp)}">`;
      for (const it of items) {
        html += `<option value="${esc(it.run_id)}">${esc(it.label)}</option>`;
      }
      html += "</optgroup>";
    }
    return html;
  };
  $("runASelect").innerHTML = buildOpts(true);
  $("runBSelect").innerHTML = buildOpts(true);

  if (dsRuns.length > 0) {
    // Prefer reranked / full_val run first
    const bestDefault = dsRuns.find((r) => r.label.includes("Rerank") || r.label.includes("MLLM-S1 + Reranked")) || dsRuns[0];
    state.runA = bestDefault.run_id;
    $("runASelect").value = state.runA;
    if (dsRuns.length > 1) {
      const second = dsRuns.find((r) => r.run_id !== state.runA) || dsRuns[0];
      state.runB = second.run_id;
      $("runBSelect").value = state.runB;
    } else {
      state.runB = "";
    }
  } else {
    state.runA = "";
    state.runB = "";
  }
}

function populateFilterDropdowns(facets) {
  const fill = (id, items, defaultLabel) => {
    const sel = $(id);
    sel.innerHTML = `<option value="">${esc(defaultLabel)}</option>` +
      (items || []).map((x) => `<option value="${esc(x.value)}">${esc(x.value)} (${x.count})</option>`).join("");
  };
  fill("filterCategory", facets.query_category, "All Categories");
  fill("compareCategory", facets.query_category, "All Categories");
  fill("filterModality", facets.modality_mode, "1-Img & 2-Img");
  fill("filterSyntax", facets.syntax_style, "All Styles");
  fill("filterSkinTone", facets.skin_tone_bucket, "All Skin Tones");
  fill("filterLength", facets.length_category, "All Lengths");
}

function renderCompliance(ov) {
  const badge = $("complianceBadge");
  const banner = $("complianceBanner");
  if (ov.eval_only) {
    badge.className = "badge badge-eval";
    badge.textContent = "EVAL-ONLY · NO TUNING (DR-02)";
    banner.classList.remove("hidden");
    banner.textContent = "PinPoint Private Test Benchmark (Read-Only): Use exclusively for visual inspection, baseline comparison, and post-inference analysis. NEVER train or tune hyperparameters on PinPoint labels (CS419 DR-02).";
  } else {
    badge.className = "badge badge-dev";
    badge.textContent = "TRAIN / DEV SPLIT";
    banner.classList.add("hidden");
  }
}

async function onRunAChanged() {
  if (!state.runA) {
    state.runSummary = null;
    renderRunOverview(null);
    await loadQueries();
    return;
  }
  state.runSummary = await api(`/api/runs/${encodeURIComponent(state.runA)}/summary`);
  renderRunOverview(state.runSummary);
  await loadQueries();
  if (state.selectedQueryId) {
    await selectQuery(state.selectedQueryId);
  }
}

/* ---------- OVERVIEW TAB ---------- */
function renderDatasetOverview(ov) {
  $("dsKindTag").textContent = `${ov.kind.toUpperCase()} · ${ov.split}`;
  $("dsDesc").textContent = ov.description;
  const s = ov.stats;
  const cards = [
    ["Corpus Images", s.num_corpus_images.toLocaleString()],
    ["Total Queries", s.num_queries.toLocaleString()],
    ["Labeled Queries", s.num_labeled_queries.toLocaleString()],
    ["Multi-Image %", `${s.pct_multi_image}% (${s.num_multi_image_queries})`],
    ["Question %", `${s.pct_question}% (${s.num_question_queries})`],
    ["Negation Cue %", `${s.pct_negation}% (${s.num_negation_queries})`],
    ["Avg Positives", s.avg_positives],
    ["Avg Hard Negs", s.avg_hard_negatives],
    ["Paraphrase Groups", s.paraphrase_clusters.toLocaleString()],
  ];
  $("dsKpis").innerHTML = cards
    .map(([k, v]) => `<div class="kpi-box"><div class="kpi-label">${esc(k)}</div><div class="kpi-val">${esc(v)}</div></div>`)
    .join("");
}

function renderRunOverview(summary) {
  if (!summary) {
    $("runMetaTag").textContent = "No run selected";
    $("runKpis").innerHTML = '<div class="muted">Select a run to inspect metrics and slice breakdowns.</div>';
    $("metricsCurveChart").innerHTML = "";
    $("sliceDimTabs").innerHTML = "";
    $("sliceChart").innerHTML = "";
    $("diagJson").textContent = "";
    return;
  }

  $("runMetaTag").textContent = `${summary.num_predictions.toLocaleString()} preds · ${summary.num_evaluated.toLocaleString()} eval`;
  const m = summary.computed_metrics || {};
  const kpis = [
    ["Overall Score", fmt(m.Overall_Score, 4)],
    ["mAP@10", fmt(m["mAP@10"], 4)],
    ["mAP@10 (no HN)", fmt(m["mAP@10_no_hn"], 4)],
    ["ΔmAP% (HN trap)", m.Delta_mAP_pct !== undefined ? `${m.Delta_mAP_pct}%` : "—"],
    ["Recall@1", fmt(m["Recall@1"], 4)],
    ["Recall@10", fmt(m["Recall@10"], 4)],
    ["Recall@50", fmt(m["Recall@50"], 4)],
    ["NegRecall@10 ↓", fmt(m["NegRecall@10"], 4)],
    ["Ling. Sens. ↓", fmt(m.Ling_Sens, 4)],
    ["Median 1st Hit", m.Median_First_Hit ?? "—"],
  ];
  $("runKpis").innerHTML = kpis
    .map(([k, v]) => `<div class="kpi-box"><div class="kpi-label">${esc(k)}</div><div class="kpi-val">${esc(v)}</div></div>`)
    .join("");

  renderCurvesSvg(m);
  renderSliceTabs(summary.slices || {});
  $("diagJson").textContent = JSON.stringify({ reported_metrics: summary.reported_metrics, gate_reasons: summary.gate_reasons, diagnostics: summary.diagnostics }, null, 2);
}

function renderCurvesSvg(m) {
  const ks = [1, 5, 10, 25, 50];
  const mapVals = ks.map((k) => Number(m[`mAP@${k}`] || 0));
  const recVals = ks.map((k) => Number(m[`Recall@${k}`] || 0));
  const W = 460, H = 190, padL = 40, padR = 20, padT = 20, padB = 30;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xPos = (i) => padL + (i / (ks.length - 1)) * plotW;
  const yPos = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

  const poly = (vals) => vals.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
  let grid = "";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
    const y = yPos(tick);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3"/>`;
    grid += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="var(--muted)" font-size="10">${tick.toFixed(2)}</text>`;
  });
  ks.forEach((k, i) => {
    grid += `<text x="${xPos(i)}" y="${H - 8}" text-anchor="middle" fill="var(--muted)" font-size="10.5">@${k}</text>`;
  });

  const dots = (vals, color) => vals.map((v, i) =>
    `<circle cx="${xPos(i)}" cy="${yPos(v)}" r="4" fill="${color}"><title>@${ks[i]}: ${v.toFixed(4)}</title></circle>`
  ).join("");

  $("metricsCurveChart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:200px;">
      ${grid}
      <polyline fill="none" stroke="var(--accent)" stroke-width="2.5" points="${poly(mapVals)}"/>
      <polyline fill="none" stroke="var(--pos)" stroke-width="2.5" points="${poly(recVals)}"/>
      ${dots(mapVals, "var(--accent)")}
      ${dots(recVals, "var(--pos)")}
      <text x="${padL + 8}" y="14" fill="var(--accent)" font-size="11" font-weight="700">● mAP@K</text>
      <text x="${padL + 80}" y="14" fill="var(--pos)" font-size="11" font-weight="700">● Recall@K</text>
    </svg>`;
}

function renderSliceTabs(slices) {
  const keys = Object.keys(slices);
  if (!keys.length) {
    $("sliceDimTabs").innerHTML = "";
    $("sliceChart").innerHTML = '<div class="muted">No labeled slice breakdown available for this run.</div>';
    return;
  }
  if (!keys.includes(state.activeSliceDim)) state.activeSliceDim = keys[0];

  const labels = {
    query_category: "Category",
    l1_interest: "L1 Interest",
    skin_tone_bucket: "Skin Tone (Fairness)",
    modality_mode: "1-Img vs 2-Img",
    syntax_style: "Question vs Imperative",
    length_category: "Length",
    has_negation: "Negation Cue",
  };

  $("sliceDimTabs").innerHTML = keys
    .map((k) => `<button class="pill-btn ${k === state.activeSliceDim ? "active" : ""}" data-sdim="${esc(k)}">${esc(labels[k] || k)}</button>`)
    .join("");
  document.querySelectorAll("[data-sdim]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeSliceDim = btn.dataset.sdim;
      renderSliceTabs(slices);
    });
  });

  const rows = slices[state.activeSliceDim] || [];
  $("sliceChart").innerHTML = `
    <table class="slice-table">
      <thead>
        <tr>
          <th>Slice</th><th>Queries</th><th>mAP@10</th><th>Visual mAP@10</th>
          <th>Recall@10</th><th>Recall@50</th><th>Hit@1</th><th>NegRecall@10 ↓</th><th>Overall</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map((r) => `
          <tr class="clickable" data-slice-dim="${esc(state.activeSliceDim)}" data-slice-val="${esc(r.slice)}">
            <td><strong>${esc(r.slice)}</strong></td>
            <td>${r.count}</td>
            <td>${fmt(r["mAP@10"], 4)}</td>
            <td><span class="bar-track"><span class="bar-fill" style="width:${Math.min(100, r["mAP@10"] * 100)}%"></span></span></td>
            <td>${fmt(r["Recall@10"], 4)}</td>
            <td>${fmt(r["Recall@50"], 4)}</td>
            <td>${fmt(r["HitRate@1"], 4)}</td>
            <td>${fmt(r["NegRecall@10"], 4)} <span class="bar-track" style="width:65px"><span class="bar-fill-neg" style="width:${Math.min(100, r["NegRecall@10"] * 100)}%"></span></span></td>
            <td><strong>${fmt(r.Overall_Score, 4)}</strong></td>
          </tr>`).join("")}
      </tbody>
    </table>`;

  $("sliceChart").querySelectorAll("tr.clickable").forEach((tr) => {
    tr.addEventListener("click", () => {
      const dim = tr.dataset.sliceDim;
      const val = tr.dataset.sliceVal;
      const map = {
        query_category: "filterCategory",
        modality_mode: "filterModality",
        syntax_style: "filterSyntax",
        skin_tone_bucket: "filterSkinTone",
        length_category: "filterLength",
        has_negation: "filterNegation",
      };
      if (map[dim]) {
        $(map[dim]).value = val;
        state.queriesPage.offset = 0;
        switchTab("inspector");
        loadQueries();
      }
    });
  });
}

/* ---------- QUERY INSPECTOR ---------- */
async function loadQueries() {
  if (!state.datasetId) return;
  const params = new URLSearchParams({
    q: $("searchInput").value.trim(),
    category: $("filterCategory").value,
    modality: $("filterModality").value,
    syntax: $("filterSyntax").value,
    skin_tone: $("filterSkinTone").value,
    length: $("filterLength").value,
    negation: $("filterNegation").value,
    run_id: state.runA || "",
    outcome: $("filterOutcome").value,
    sort: $("sortSelect").value,
    offset: String(state.queriesPage.offset),
    limit: String(state.queriesPage.limit),
  });
  const data = await api(`/api/datasets/${encodeURIComponent(state.datasetId)}/queries?${params}`);
  state.queriesPage.total = data.total;
  state.queriesPage.items = data.items || [];

  const start = data.total === 0 ? 0 : data.offset + 1;
  const end = Math.min(data.offset + data.limit, data.total);
  $("queryCountLabel").textContent = `${start}-${end} / ${data.total}`;

  const list = $("queryList");
  if (!state.queriesPage.items.length) {
    list.innerHTML = '<div class="muted" style="padding:12px;">No queries match filters.</div>';
    return;
  }

  list.innerHTML = state.queriesPage.items.map((item) => {
    const ev = item.eval;
    const thumb = item.reference_urls?.[0] || "";
    const active = item.query_id === state.selectedQueryId ? "active" : "";
    let badges = "";
    if (item.is_multi_image) badges += '<span class="tag tag-ref">2-IMG</span>';
    if (item.has_negation) badges += '<span class="tag tag-neg">NEG</span>';
    if (item.is_question) badges += '<span class="tag tag-info">?</span>';
    if (ev) {
      badges += `<span class="tag ${ev.hit10 > 0 ? "tag-pos" : "tag-neg"}">AP10:${fmt(ev.ap10, 2)}</span>`;
      if (ev.first_pos_rank) badges += `<span class="tag tag-info">#${ev.first_pos_rank}</span>`;
      if (ev.neg10_count > 0) badges += `<span class="tag tag-neg">HN:${ev.neg10_count}</span>`;
    }
    return `
      <div class="q-item ${active}" data-qid="${esc(item.query_id)}">
        <img class="q-item-thumb" src="${esc(thumb)}" loading="lazy" alt="" />
        <div class="q-item-body">
          <div class="q-item-top">
            <span class="mono-tag">${esc(item.query_id)}</span>
            <span>${esc(item.query_category || "")}</span>
          </div>
          <div class="q-item-text" title="${esc(item.instruction)}">${esc(item.instruction)}</div>
          <div class="q-item-badges">${badges}</div>
        </div>
      </div>`;
  }).join("");

  list.querySelectorAll(".q-item").forEach((el) => {
    el.addEventListener("click", () => selectQuery(el.dataset.qid));
  });

  if (!state.selectedQueryId && state.queriesPage.items.length) {
    selectQuery(state.queriesPage.items[0].query_id);
  }
}

function stepQuery(delta) {
  const items = state.queriesPage.items;
  if (!items.length) return;
  const idx = items.findIndex((x) => x.query_id === state.selectedQueryId);
  const next = Math.max(0, Math.min(items.length - 1, idx + delta));
  selectQuery(items[next].query_id);
}

async function selectQuery(queryId) {
  state.selectedQueryId = queryId;
  document.querySelectorAll(".q-item").forEach((el) => el.classList.toggle("active", el.dataset.qid === queryId));

  const data = await api(`/api/datasets/${encodeURIComponent(state.datasetId)}/queries/${encodeURIComponent(queryId)}?run_id=${encodeURIComponent(state.runA || "")}`);
  state.selectedDetail = data;

  $("queryDetailPlaceholder").classList.add("hidden");
  $("queryDetailView").classList.remove("hidden");

  const q = data.query;
  $("heroQid").textContent = q.query_id;
  $("heroInstruction").textContent = q.modification_text;

  $("heroRefs").innerHTML = q.reference_images.map((r, i) => `
    <div class="hero-ref-card" onclick="openLightbox('${esc(r.image_url)}', 'Reference ${i + 1}: ${esc(r.image_id)}')">
      <img src="${esc(r.image_url)}" alt="${esc(r.image_id)}" />
      <div class="hero-ref-cap">Ref #${i + 1} · ${esc(r.image_id)}</div>
    </div>`).join("");

  const tags = [
    q.query_category ? `<span class="tag tag-info">${esc(q.query_category)}</span>` : "",
    q.l1_interest ? `<span class="tag tag-info">${esc(q.l1_interest)}</span>` : "",
    q.skin_tone_bucket && q.skin_tone_bucket !== "UNKNOWN" ? `<span class="tag tag-soft">Tone: ${esc(q.skin_tone_bucket)}</span>` : "",
    q.is_multi_image ? '<span class="tag tag-ref">Multi-Image</span>' : "",
    q.is_question ? '<span class="tag tag-info">Question</span>' : "",
    q.has_negation ? '<span class="tag tag-neg">Negation</span>' : "",
    `<span class="tag">${q.token_count} tokens (${esc(q.length_category)})</span>`,
  ].filter(Boolean).join("");
  $("heroTags").innerHTML = tags;

  const rt = data.run_trace;
  const ev = rt?.eval;
  const kpis = ev ? [
    `AP@10: <strong>${fmt(ev.ap10, 4)}</strong>`,
    `Recall@10: <strong>${fmt(ev.recall10, 4)}</strong>`,
    `Recall@50: <strong>${fmt(ev.recall50, 4)}</strong>`,
    `1st Positive: <strong>${ev.first_pos_rank ? "#" + ev.first_pos_rank : "Miss"}</strong>`,
    ev.stage1_first_pos_rank ? `Stage-1 1st Pos: <strong>#${ev.stage1_first_pos_rank}</strong>` : "",
    ev.rank_gain !== null ? `Rank Gain: <strong style="color:${ev.rank_gain >= 0 ? "var(--pos)" : "var(--neg)"}">${ev.rank_gain >= 0 ? "+" : ""}${ev.rank_gain}</strong>` : "",
    `Hard Neg @10: <strong>${ev.neg10_count}</strong>`,
    rt?.gate_reason ? `Gate: <strong>${esc(rt.gate_reason)}</strong> (${rt.reranked_count})` : "",
  ].filter(Boolean) : [`Positives: <strong>${q.n_pos}</strong>`, `Hard Negs: <strong>${q.n_neg}</strong>`];
  $("heroMetrics").innerHTML = kpis.map((s) => `<div class="mini-kpi">${s}</div>`).join("");

  if (q.paraphrase_siblings && q.paraphrase_siblings.length > 1) {
    $("heroSiblings").innerHTML = '<span class="muted" style="align-self:center;">Paraphrases / Group:</span>' +
      q.paraphrase_siblings.map((s) =>
        `<button class="sib-chip ${s.is_current ? "current" : ""}" onclick="selectQuery('${esc(s.query_id)}')">${esc(s.syntax_style)}: ${esc(s.instruction)}</button>`
      ).join("");
  } else {
    $("heroSiblings").innerHTML = "";
  }

  $("gtPosCount").textContent = q.positives.length;
  $("gtNegCount").textContent = q.hard_negatives.length;
  $("gtSoftCount").textContent = (q.soft_positives.length || q.group_members.length);
  $("gtMissCount").textContent = rt?.missed_positives?.length || 0;
  renderGtStrip();

  renderRankedGrid(rt?.ranked_items || []);
  renderTraceAnalytics(data);
}

function renderGtStrip() {
  const d = state.selectedDetail;
  if (!d) return;
  const q = d.query;
  let items = [];
  if (state.gtTab === "positives") items = q.positives.map((x) => ({ ...x, cap: `POS · ${x.image_id}`, cls: "label-positive" }));
  else if (state.gtTab === "negatives") items = q.hard_negatives.map((x) => ({ ...x, cap: `HN · ${x.image_id}`, cls: "label-hard_negative" }));
  else if (state.gtTab === "soft") {
    items = q.soft_positives.length
      ? q.soft_positives.map((x) => ({ ...x, cap: `SOFT ${x.score} · ${x.image_id}`, cls: "label-soft_positive" }))
      : q.group_members.map((x) => ({ ...x, cap: `SET · ${x.image_id}`, cls: "" }));
  } else if (state.gtTab === "missed") {
    items = (d.run_trace?.missed_positives || []).map((x) => ({ ...x, cap: `S1:#${x.stage1_rank ?? "—"} · ${x.image_id}`, cls: "label-positive" }));
  }

  const refUrl = q.reference_images?.[0]?.image_url || "";
  $("gtStrip").innerHTML = items.length
    ? items.map((x) => `
      <div class="mini-card ${x.cls}" onclick="openCompareLightbox('${esc(refUrl)}', '${esc(x.image_url)}', '${esc(x.cap)}')">
        <img src="${esc(x.image_url)}" loading="lazy" alt="" />
        <div class="cap" title="${esc(x.cap)}">${esc(x.cap)}</div>
      </div>`).join("")
    : '<div class="muted">None in this bucket.</div>';
}

function renderRankedGrid(items) {
  if (!items.length) {
    $("rankedGrid").innerHTML = '<div class="muted">No ranked predictions for this query in the selected run.</div>';
    return;
  }
  const refUrl = state.selectedDetail?.query?.reference_images?.[0]?.image_url || "";
  const instr = state.selectedDetail?.query?.modification_text || "";
  $("rankedGrid").innerHTML = items.map((it) => {
    let deltaHtml = "";
    if (it.rank_delta !== null && it.rank_delta !== 0) {
      deltaHtml = `<span class="delta-badge ${it.rank_delta > 0 ? "delta-up" : "delta-down"}">${it.rank_delta > 0 ? "↑+" : "↓"}${it.rank_delta}</span>`;
    }
    const labelBadge = it.label !== "neutral" ? `<span class="tag tag-${it.label === "positive" ? "pos" : it.label === "hard_negative" ? "neg" : it.label === "soft_positive" ? "soft" : "ref"}">${it.label.replace("_", " ").toUpperCase()}</span>` : "";
    return `
      <div class="cand-card label-${esc(it.label)}" onclick="openCompareLightbox('${esc(refUrl)}', '${esc(it.image_url)}', 'Rank #${it.rank} · ${esc(it.image_id)}', '${esc(instr)}')">
        <div class="cand-img-wrap">
          <img src="${esc(it.image_url)}" loading="lazy" alt="" />
          <span class="rank-badge">#${it.rank}${it.stage1_rank ? ` (S1:#${it.stage1_rank})` : ""}</span>
          ${deltaHtml}
        </div>
        <div class="cand-body">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
            ${labelBadge}
          </div>
          <div class="cand-id" title="${esc(it.image_id)}">${esc(it.image_id)}</div>
          ${it.stage1_score !== null ? `<div class="score-row"><span>Stage1</span><span>${fmt(it.stage1_score, 3)}</span></div>` : ""}
          ${it.rerank_prob !== null ? `<div class="score-row"><span>P(yes)</span><span>${fmt(it.rerank_prob, 3)}</span></div>` : ""}
        </div>
      </div>`;
  }).join("");
}

function renderTraceAnalytics(data) {
  const rt = data.run_trace;
  const items = (rt?.ranked_items || []).filter((x) => x.stage1_score !== null && x.rerank_prob !== null);
  const card = $("traceAnalyticsCard");
  if (!items.length) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");

  // Scatter SVG: Stage1 score vs P(yes)
  const W = 440, H = 220, padL = 42, padR = 16, padT = 16, padB = 30;
  const s1s = items.map((x) => x.stage1_score);
  const minX = Math.min(...s1s), maxX = Math.max(...s1s);
  const spanX = Math.max(1e-6, maxX - minX);
  const xp = (v) => padL + ((v - minX) / spanX) * (W - padL - padR);
  const yp = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * (H - padT - padB);
  const colorOf = (lbl) => lbl === "positive" ? "var(--pos)" : lbl === "hard_negative" ? "var(--neg)" : lbl === "soft_positive" ? "var(--soft)" : "var(--muted)";

  const pts = items.map((it) =>
    `<circle cx="${xp(it.stage1_score).toFixed(1)}" cy="${yp(it.rerank_prob).toFixed(1)}" r="${it.label === "neutral" ? 3.5 : 5.5}" fill="${colorOf(it.label)}" opacity="${it.label === "neutral" ? 0.65 : 0.95}"><title>#${it.rank} ${it.image_id} (${it.label}) | S1=${it.stage1_score}, P(yes)=${it.rerank_prob}</title></circle>`
  ).join("");

  $("scatterChart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:230px;">
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border)"/>
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border)"/>
      <text x="${W / 2}" y="${H - 6}" text-anchor="middle" fill="var(--muted)" font-size="11">Stage-1 Score (${minX.toFixed(3)} .. ${maxX.toFixed(3)})</text>
      <text x="12" y="${H / 2}" transform="rotate(-90 12 ${H / 2})" text-anchor="middle" fill="var(--muted)" font-size="11">Reranker P(yes)</text>
      ${pts}
    </svg>`;

  if (data.eval_only || !rt.can_simulate_fusion) {
    $("traceComplianceNote").textContent = data.eval_only ? "What-If Fusion disabled on PinPoint (DR-02)" : "";
    $("simPanel").innerHTML = `<div class="muted">${data.eval_only ? "Compliance Lock (DR-02): Parameter simulation is blocked on PinPoint." : "Run lacks full Stage-1 + Rerank cache for live simulation."}</div>`;
    return;
  }

  $("traceComplianceNote").textContent = "CIRR / Dev Live Fusion Sandbox";
  $("simPanel").innerHTML = `
    <strong>What-If Fusion Simulator (Single Query Preview)</strong>
    <div class="sim-slider"><span>Rerank α</span><input id="simAlpha" type="range" min="0" max="1" step="0.02" value="0.68" /><span id="simAlphaVal">0.68</span></div>
    <div class="sim-slider"><span>Clone Penalty γ</span><input id="simClone" type="range" min="0" max="0.6" step="0.05" value="0" /><span id="simCloneVal">0.00</span></div>
    <div class="sim-slider"><span>Tail Prior</span><input id="simTail" type="range" min="0" max="1" step="0.05" value="0" /><span id="simTailVal">0.00</span></div>
    <div id="simOutput" class="muted">Adjust sliders to re-rank cached Stage-1 &amp; P(yes) scores.</div>`;

  const runSim = async () => {
    const a = $("simAlpha").value, c = $("simClone").value, t = $("simTail").value;
    $("simAlphaVal").textContent = Number(a).toFixed(2);
    $("simCloneVal").textContent = Number(c).toFixed(2);
    $("simTailVal").textContent = Number(t).toFixed(2);
    const res = await api(`/api/runs/${encodeURIComponent(state.runA)}/simulate?query_id=${encodeURIComponent(data.query.query_id)}&alpha=${a}&clone_penalty=${c}&tail_prior=${t}`);
    $("simOutput").innerHTML = `Simulated → <strong>AP@10: ${fmt(res.eval.ap10, 4)}</strong> · First Hit: <strong>#${res.eval.first_pos_rank ?? "Miss"}</strong> · Hard-Neg@10: <strong>${res.eval.neg10_count}</strong>`;
    renderRankedGrid(res.ranked_items);
  };
  ["simAlpha", "simClone", "simTail"].forEach((id) => $(id).addEventListener("input", runSim));
}

/* ---------- COMPARE TAB ---------- */
async function runComparison() {
  if (!state.runA || !state.runB) return alert("Select both Run A and Run B in the top bar.");
  const cat = $("compareCategory").value;
  const cmp = await api(`/api/compare?dataset_id=${encodeURIComponent(state.datasetId)}&run_a=${encodeURIComponent(state.runA)}&run_b=${encodeURIComponent(state.runB)}&category=${encodeURIComponent(cat)}`);
  if (!cmp.shared_queries) {
    $("compareSummary").innerHTML = '<div class="muted">No shared evaluated queries found between Run A and Run B.</div>';
    $("compareListsWrap").style.display = "none";
    return;
  }

  const keys = ["Overall_Score", "mAP@10", "mAP@1", "Recall@10", "Recall@50", "NegRecall@10", "Ling_Sens"];
  const o = cmp.outcomes;
  const p = cmp.pool50_complementarity;

  $("compareSummary").innerHTML = `
    <div class="kpi-grid" style="margin-bottom:12px;">
      <div class="kpi-box"><div class="kpi-label">Shared Queries</div><div class="kpi-val">${cmp.shared_queries}</div></div>
      <div class="kpi-box"><div class="kpi-label">Run B Wins (AP10)</div><div class="kpi-val" style="color:var(--pos)">${o.b_wins}</div></div>
      <div class="kpi-box"><div class="kpi-label">Run B Losses</div><div class="kpi-val" style="color:var(--neg)">${o.b_losses}</div></div>
      <div class="kpi-box"><div class="kpi-label">Ties</div><div class="kpi-val">${o.ties}</div></div>
      <div class="kpi-box"><div class="kpi-label">Pool@50 Both Hit</div><div class="kpi-val">${p.both_hit50}</div></div>
      <div class="kpi-box"><div class="kpi-label">Only Run A Hit</div><div class="kpi-val">${p.only_a_hit50}</div></div>
      <div class="kpi-box"><div class="kpi-label">Only Run B Hit</div><div class="kpi-val" style="color:var(--accent)">${p.only_b_hit50}</div></div>
      <div class="kpi-box"><div class="kpi-label">Union Potential</div><div class="kpi-val">${p.union_hit50} / ${cmp.shared_queries}</div></div>
    </div>
    <table class="slice-table">
      <thead><tr><th>Metric</th><th>Run A (${esc(cmp.run_a.label)})</th><th>Run B (${esc(cmp.run_b.label)})</th><th>Delta (B - A)</th></tr></thead>
      <tbody>
        ${keys.map((k) => {
          const d = cmp.deltas[k] ?? 0;
          const goodNeg = k === "NegRecall@10" || k === "Ling_Sens";
          const isGood = goodNeg ? d < 0 : d > 0;
          const cls = d === 0 ? "" : (isGood ? "kpi-delta-pos" : "kpi-delta-neg");
          return `<tr><td><strong>${esc(k)}</strong></td><td>${fmt(cmp.metrics_a[k], 5)}</td><td>${fmt(cmp.metrics_b[k], 5)}</td><td class="${cls}">${d >= 0 ? "+" : ""}${fmt(d, 5)}</td></tr>`;
        }).join("")}
      </tbody>
    </table>`;

  $("compareListsWrap").style.display = "grid";
  const renderDiffList = (elId, rows, positive) => {
    $(elId).innerHTML = rows.map((r) => `
      <div class="diff-row" onclick="loadSideBySide('${esc(r.query_id)}')">
        <div style="min-width:0;flex:1;">
          <div><span class="mono-tag">${esc(r.query_id)}</span> <span class="muted">${esc(r.category)}</span></div>
          <div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:600;">${esc(r.instruction)}</div>
        </div>
        <div style="text-align:right;white-space:nowrap;">
          <div class="${positive ? "kpi-delta-pos" : "kpi-delta-neg"}">${r.delta_ap10 >= 0 ? "+" : ""}${fmt(r.delta_ap10, 3)} AP10</div>
          <div class="muted">#${r.first_pos_a ?? "—"} → #${r.first_pos_b ?? "—"}</div>
        </div>
      </div>`).join("");
  };
  renderDiffList("compareWinsList", cmp.top_wins, true);
  renderDiffList("compareLossesList", cmp.top_losses, false);
}

async function loadSideBySide(queryId) {
  const data = await api(`/api/compare/query?dataset_id=${encodeURIComponent(state.datasetId)}&run_a=${encodeURIComponent(state.runA)}&run_b=${encodeURIComponent(state.runB)}&query_id=${encodeURIComponent(queryId)}`);
  $("compareSideBySide").classList.remove("hidden");
  $("cmpSideTitle").textContent = `${data.query.query_id}: "${data.query.instruction}"`;

  const strip = (items, showDelta) => items.slice(0, 20).map((it) => `
    <div class="film-card label-${esc(it.label)}" onclick="openLightbox('${esc(it.image_url)}', '#${it.rank} ${esc(it.image_id)}')">
      <img src="${esc(it.image_url)}" loading="lazy" alt="" />
      <div class="cap">#${it.rank} ${showDelta && it.vs_a_delta !== null ? `(${it.vs_a_delta >= 0 ? "+" : ""}${it.vs_a_delta})` : ""} · ${esc(it.label === "neutral" ? "" : it.label)}</div>
    </div>`).join("");

  $("cmpSideBody").innerHTML = `
    <div style="display:flex;gap:8px;margin-bottom:10px;align-items:center;">
      ${data.query.reference_images.map((r) => `<img src="${esc(r.image_url)}" style="width:72px;height:72px;object-fit:cover;border-radius:8px;border:2px solid var(--ref);" />`).join("")}
      <div class="muted">Ref image(s) · Category: ${esc(data.query.query_category)}</div>
    </div>
    <div><strong>Run A (${esc(data.run_a.label)})</strong> — AP@10: ${fmt(data.run_a.eval?.ap10, 4)} · 1st Hit: #${data.run_a.eval?.first_pos_rank ?? "Miss"}</div>
    <div class="filmstrip">${strip(data.run_a.ranked_items, false)}</div>
    <div style="margin-top:8px;"><strong>Run B (${esc(data.run_b.label)})</strong> — AP@10: ${fmt(data.run_b.eval?.ap10, 4)} · 1st Hit: #${data.run_b.eval?.first_pos_rank ?? "Miss"}</div>
    <div class="filmstrip">${strip(data.run_b.ranked_items, true)}</div>`;
  $("compareSideBySide").scrollIntoView({ behavior: "smooth" });
}

/* ---------- PARAPHRASE LAB ---------- */
async function loadParaphrases() {
  if (!state.datasetId) return;
  const params = new URLSearchParams({
    run_id: state.runA || "",
    q: $("paraSearch").value.trim(),
    sort: $("paraSort").value,
    offset: String(state.paraOffset),
    limit: String(state.paraLimit),
  });
  const data = await api(`/api/datasets/${encodeURIComponent(state.datasetId)}/paraphrases?${params}`);
  const list = $("paraClustersList");
  if (!data.items.length) {
    list.innerHTML = '<div class="muted">No multi-paraphrase clusters found in this dataset/filter.</div>';
    return;
  }
  list.innerHTML = data.items.map((cl) => `
    <div class="para-cluster">
      <div class="para-head">
        ${cl.reference_images.map((r) => `<img src="${esc(r.image_url)}" style="width:58px;height:58px;object-fit:cover;border-radius:7px;border:2px solid var(--ref);" />`).join("")}
        <div>
          <div><span class="mono-tag">${esc(cl.base_query_id)}</span> <span class="tag tag-info">${esc(cl.query_category)}</span></div>
          <div class="muted">${cl.n_variants} variants · Spread (Ling.Sens): <strong>${fmt(cl.ap10_spread, 4)}</strong> · Mean AP@10: <strong>${fmt(cl.mean_ap10, 4)}</strong></div>
        </div>
      </div>
      <div class="para-variants">
        ${cl.variants.map((v) => `
          <div class="para-var" onclick="jumpToQuery('${esc(v.query_id)}')">
            <div style="display:flex;justify-content:space-between;font-size:11px;" class="muted">
              <span>${esc(v.query_id)} · ${esc(v.syntax_style)}</span>
              <span>${v.ap10 !== null ? `AP10: <strong>${fmt(v.ap10, 3)}</strong> (#${v.first_pos_rank ?? "—"})` : ""}</span>
            </div>
            <div style="font-weight:600;margin-top:4px;">${esc(v.instruction)}</div>
          </div>`).join("")}
      </div>
    </div>`).join("");
}

function jumpToQuery(qid) {
  switchTab("inspector");
  selectQuery(qid);
}

/* ---------- CORPUS & CUSTOM LOADERS ---------- */
async function loadCorpus() {
  if (!state.datasetId) return;
  const q = $("corpusSearch").value.trim();
  const data = await api(`/api/datasets/${encodeURIComponent(state.datasetId)}/corpus?q=${encodeURIComponent(q)}&offset=${state.corpusOffset}&limit=${state.corpusLimit}`);
  $("corpusGrid").innerHTML = data.items.map((it) => `
    <div class="mini-card" style="width:auto;" onclick="openLightbox('${esc(it.image_url)}', '${esc(it.image_id)}')">
      <img src="${esc(it.image_url)}" loading="lazy" alt="" />
      <div class="cap" title="${esc(it.image_id)}">${esc(it.image_id)}</div>
    </div>`).join("");
}

async function handleUploadRun(e) {
  e.preventDefault();
  const fd = new FormData(e.target);
  $("uploadStatus").textContent = "Uploading…";
  try {
    const res = await api("/api/custom/upload_run", { method: "POST", body: fd });
    $("uploadStatus").textContent = `Uploaded & registered as '${res.run_id}'. Refreshing…`;
    await onDatasetChanged();
  } catch (err) {
    $("uploadStatus").textContent = `Error: ${err.message}`;
  }
}

async function handleRegisterRun(e) {
  e.preventDefault();
  const fd = new FormData(e.target);
  const body = Object.fromEntries(fd.entries());
  $("regStatus").textContent = "Registering…";
  try {
    await api("/api/custom/register_run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    $("regStatus").textContent = `Registered '${body.id}'. Refreshing…`;
    await onDatasetChanged();
  } catch (err) {
    $("regStatus").textContent = `Error: ${err.message}`;
  }
}

/* ---------- LIGHTBOX ---------- */
window.openLightbox = (imgUrl, title) => {
  $("modalTitle").textContent = title || "";
  $("modalBody").innerHTML = `<img src="${esc(imgUrl)}" alt="" />`;
  $("lightboxModal").classList.remove("hidden");
};

window.openCompareLightbox = (refUrl, candUrl, title, instr = "") => {
  $("modalTitle").textContent = title || "";
  $("modalBody").innerHTML = `
    <div><div class="muted" style="margin-bottom:4px;">Reference Image</div><img src="${esc(refUrl)}" alt="" /></div>
    <div><div class="muted" style="margin-bottom:4px;">Candidate ${instr ? "· " + esc(instr) : ""}</div><img src="${esc(candUrl)}" alt="" /></div>`;
  $("lightboxModal").classList.remove("hidden");
};

window.selectQuery = selectQuery;
window.jumpToQuery = jumpToQuery;
window.loadSideBySide = loadSideBySide;

function closeModal() {
  $("lightboxModal").classList.add("hidden");
}

init().catch((err) => {
  console.error(err);
  alert("Visualizer failed to initialize: " + err.message);
});
