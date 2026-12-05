"use strict";

const $ = (id) => document.getElementById(id);
const pageSize = { queries: 8, gallery: 24 };
const number = new Intl.NumberFormat("vi-VN");
const state = {
  dataset: null, run: "", query: null, detail: null,
  view: "queries", stage: "compare", queryOffset: 0, galleryOffset: 0, labeledQueries: 0,
};
const requests = { dataset: 0, list: 0, details: 0, gallery: 0 };
const errors = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => errors[character]);

async function get(path, params = {}) {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value !== ""));
  const res = await fetch("/api/explorer" + path + (query.size ? "?" + query : ""));
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : "Không thể tải dữ liệu (" + res.status + ").");
  }
  return res.json();
}

function error(message = "") {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function background(promise) {
  promise.catch((failure) => error(failure.message));
}

function empty(message) {
  return '<p class="empty">' + escape(message) + "</p>";
}

function count(value) {
  return value == null ? "—" : number.format(value);
}

function photo(item) {
  if (!item.url) return "";
  return '<button class="photo" type="button" title="' + escape(item.title) +
    '" aria-label="Mở ảnh ' + escape(item.title) + '" data-photo="' + escape(item.url) +
    '" data-name="' + escape(item.title) + '"><img src="' + escape(item.url) +
    '" alt="' + escape(item.title) + '" loading="lazy" decoding="async"></button>';
}

function press(selector, key, value) {
  for (const button of document.querySelectorAll(selector)) {
    button.setAttribute("aria-pressed", String(button.dataset[key] === value));
  }
}

async function chooseDataset(dataset) {
  const sequence = ++requests.dataset;
  ++requests.list;
  ++requests.details;
  ++requests.gallery;
  error();
  state.dataset = dataset.id;
  state.run = "";
  state.query = null;
  state.detail = null;
  state.queryOffset = 0;
  state.galleryOffset = 0;
  state.labeledQueries = 0;
  state.stage = "compare";
  $("scenario").value = "all";
  $("query-search").value = "";
  $("gallery-search").value = "";
  $("rank-filter").value = "all";
  $("query-outcome").value = "all";
  $("query-outcome").disabled = true;
  $("covered").checked = true;
  $("coverage-label").hidden = true;
  $("run").disabled = true;
  $("run").replaceChildren();
  $("ranking").hidden = true;
  $("query-total").textContent = "";
  $("query-list").innerHTML = empty("Đang đọc truy vấn…");
  $("query-pages").replaceChildren();
  $("query-details").innerHTML = empty("Đang đọc dataset…");
  $("gallery-grid").replaceChildren();
  $("gallery-pages").replaceChildren();
  $("gallery-total").textContent = "";
  for (const id of ["image-count", "query-count", "label-count"]) $(id).textContent = "—";
  $("dataset-title").textContent = dataset.label;
  $("dataset-description").textContent = dataset.description;
  $("workspace-mode").textContent = dataset.id === "demo" ? "Demo CPU · Fallback" : "Dữ liệu địa phương";
  for (const button of $("datasets").querySelectorAll("button")) {
    button.setAttribute("aria-current", String(button.dataset.id === dataset.id));
  }

  const info = await get("/" + dataset.id + "/overview");
  if (sequence !== requests.dataset) return;
  $("image-count").textContent = count(info.images);
  $("query-count").textContent = count(info.queries);
  $("label-count").textContent = count(info.labeled_queries);
  state.labeledQueries = info.labeled_queries;
  const run = $("run");
  run.add(new Option(dataset.id === "demo" ? "Demo CPU" : "Chỉ xem truy vấn", ""));
  for (const saved of info.runs) run.add(new Option(saved.label, saved.id));
  run.disabled = !info.runs.length;
  state.run = info.runs[0]?.id ?? "";
  run.value = state.run;
  updateOutcomeFilter();
  $("coverage-label").hidden = !state.run;
  await refreshView();
}

function pageControls(id, offset, limit, total, change) {
  const container = $(id);
  container.replaceChildren();
  if (total <= limit) return;
  const back = document.createElement("button");
  back.type = "button";
  back.textContent = "Trước";
  back.disabled = offset === 0;
  back.addEventListener("click", () => change(-limit));
  const label = document.createElement("span");
  label.textContent = count(offset + 1) + "–" + count(Math.min(total, offset + limit)) + " / " + count(total);
  const next = document.createElement("button");
  next.type = "button";
  next.textContent = "Sau";
  next.disabled = offset + limit >= total;
  next.addEventListener("click", () => change(limit));
  container.append(back, label, next);
}

async function loadQueries(keepSelection = false) {
  if (!state.dataset) return;
  const sequence = ++requests.list;
  const current = keepSelection ? state.query : null;
  const topK = Number($("rank-limit").value);
  const data = await get("/" + state.dataset + "/queries", {
    q: $("query-search").value,
    scenario: $("scenario").value,
    run: state.run,
    covered: $("covered").checked,
    outcome: $("query-outcome").value,
    top_k: topK,
    offset: state.queryOffset,
    limit: pageSize.queries,
  });
  if (sequence !== requests.list) return;
  $("query-total").textContent = count(data.total);
  $("query-list").innerHTML = data.items.map((item) =>
    '<button type="button" class="query-option" data-query="' + escape(item.id) + '" aria-current="false">' +
    '<span class="query-option-heading"><span class="query-id">' + escape(item.id) + "</span>" +
    outcomeTag(resultAt(item.outcome, topK)) + '</span><span class="query-caption">' +
    escape(item.text) + "</span></button>"
  ).join("") || empty("Không có truy vấn khớp bộ lọc.");
  pageControls("query-pages", state.queryOffset, pageSize.queries, data.total, (direction) => {
    state.queryOffset += direction;
    background(loadQueries());
  });
  const selected = (data.items.find((item) => item.id === current) || data.items[0])?.id;
  if (selected) {
    await openQuery(selected);
  } else {
    ++requests.details;
    state.query = null;
    state.detail = null;
    $("query-details").innerHTML = empty("Chọn bộ lọc khác để xem truy vấn.");
    $("ranking").hidden = true;
  }
}

function resultAt(outcome, requestedK) {
  if (!outcome.labeled) return { label: "Chưa có nhãn", kind: "" };
  if (!outcome.available) return { label: "Chưa có kết quả", kind: "" };
  const k = Math.min(requestedK, outcome.available);
  const hit = outcome.first_hit != null && outcome.first_hit <= k;
  return { label: (hit ? "Hit@" : "Miss@") + k, kind: hit ? "positive" : "negative" };
}

function outcomeTag(result) {
  return '<span class="tag ' + result.kind + '">' + escape(result.label) + "</span>";
}

function updateOutcomeFilter() {
  const filter = $("query-outcome");
  filter.disabled = !state.labeledQueries || (!state.run && state.dataset !== "demo");
  if (filter.disabled) filter.value = "all";
}

function outcomePanel(title, outcome, limit) {
  const result = resultAt(outcome, limit);
  let summary = "";
  if (outcome.labeled && outcome.available) {
    summary = outcome.first_hit == null
      ? "Chưa có ảnh đúng trong " + count(outcome.available) + " hạng đã lưu."
      : "Ảnh đúng đầu tiên ở hạng " + count(outcome.first_hit) + ".";
  }
  return '<div class="outcome"><div class="outcome-header"><strong>' + escape(title) + "</strong>" +
    outcomeTag(result) + "</div>" + (summary ? '<p class="muted">' + escape(summary) + "</p>" : "") + "</div>";
}

function renderSource(source) {
  $("trace-source").hidden = !source;
  if (!source) return;
  const fields = [
    ["Cấu hình", source.config],
    ["Phạm vi", [source.subset ? count(source.subset) + " truy vấn" : "", source.shard ? "Shard " + source.shard : ""].filter(Boolean).join(" · ")],
    ["Xếp hạng", source.results],
    ["Chẩn đoán", source.diagnostics],
  ];
  $("trace-files").innerHTML = fields.filter(([, value]) => value).map(([label, value]) =>
    "<dt>" + escape(label) + '</dt><dd class="mono">' + escape(value) + "</dd>"
  ).join("");
}

function imageGroup(title, items) {
  if (!items.length) return "";
  return '<div class="image-group"><h3>' + escape(title) + ' · ' + count(items.length) +
    '</h3><div class="group-photos">' + items.map(photo).join("") + "</div></div>";
}

function renderQuery() {
  const item = state.detail;
  const tags = [
    item.flags.multi ? "Đa ảnh" : "Một ảnh",
    item.flags.negation ? "Phủ định / thay thế" : "",
    item.flags.paraphrase ? "Có diễn đạt lại" : "",
    item.labeled ? "" : "Không có nhãn công khai",
  ].filter(Boolean);
  $("query-details").innerHTML =
    '<div class="panel-heading"><h2>Đầu vào truy vấn</h2><span class="query-id">' + escape(item.id) + "</span></div>" +
    '<p class="query-title">' + escape(item.text) + "</p>" +
    (item.text === item.canonical_text ? "" :
      '<p class="canonical"><strong>Sau chuẩn hóa</strong> · ' + escape(item.canonical_text) + "</p>") +
    '<div class="tags">' + tags.map((tag) => '<span class="tag">' + escape(tag) + "</span>").join("") + "</div>" +
    '<div class="image-groups">' + imageGroup("Tham chiếu", item.references) +
    imageGroup("Ảnh đúng", item.positives) + imageGroup("Ảnh âm khó", item.negatives) + "</div>" +
    (item.paraphrases.length ? '<div><h3>Câu diễn đạt lại</h3>' + item.paraphrases.map((variant) =>
      '<button class="variant" type="button" data-query="' + escape(variant.id) + '">' +
      escape(variant.text) + "</button>").join("") + "</div>" : "");
}

async function openQuery(id) {
  const sequence = ++requests.details;
  state.query = id;
  state.detail = null;
  error();
  for (const button of $("query-list").querySelectorAll("button")) {
    button.setAttribute("aria-current", String(button.dataset.query === id));
  }
  $("query-details").innerHTML = empty("Đang đọc chi tiết truy vấn…");
  $("ranking").hidden = true;
  const details = await get("/" + state.dataset + "/queries/" + encodeURIComponent(id), { run: state.run });
  if (sequence !== requests.details) return;
  state.detail = details;
  renderQuery();
  renderRanking();
}

function relation(item) {
  return item.relation === "positive" ? '<span class="tag positive">Ảnh đúng</span>' :
    item.relation === "negative" ? '<span class="tag negative">Âm khó</span>' : "";
}

function score(value) {
  return value == null ? "—" : Number(value).toFixed(3);
}

function rankCell(rank, value) {
  return '<td class="num">' + (rank == null ? "—" : "<strong>#" + rank + "</strong>") +
    (value == null ? "" : ' <span class="muted">' + score(value) + "</span>") + "</td>";
}

function change(item) {
  if (item.stage1_rank == null || item.final_rank == null) return "—";
  const amount = item.stage1_rank - item.final_rank;
  if (!amount) return "0";
  return amount > 0 ? '<span class="up">↑ ' + amount + "</span>" : '<span class="down">↓ ' + (-amount) + "</span>";
}

function comparison(items) {
  return '<div class="rank-scroll"><table class="rank-table"><thead><tr>' +
    '<th scope="col">Ứng viên</th><th scope="col">Stage 1 · Cosine</th><th scope="col">Stage 2 · P(yes)</th>' +
    '<th scope="col">Cuối · Điểm trộn</th><th scope="col">Đổi hạng</th></tr></thead><tbody>' +
    items.map((item) =>
      '<tr><td><div class="candidate-label">' + photo(item) + '<div><div class="mono">' +
      escape(item.id) + "</div>" + relation(item) + "</div></div></td>" +
      rankCell(item.stage1_rank, item.stage1_score) + rankCell(item.rerank_rank, item.rerank_score) +
      rankCell(item.final_rank, item.final_score) + '<td class="num">' + change(item) + "</td></tr>"
    ).join("") + "</tbody></table></div>";
}

function renderRanking() {
  if (!state.detail) return;
  const trace = state.detail.trace;
  const stages = {
    compare: trace.candidates.length > 0,
    stage1: trace.stage1_count > 0,
    rerank: trace.rerank_count > 0,
    final: trace.final_count > 0,
  };
  if (!stages[state.stage]) state.stage = "compare";
  for (const button of $("stages").querySelectorAll("button")) button.disabled = !stages[button.dataset.stage];
  press("#stages button", "stage", state.stage);
  $("ranking").hidden = false;
  const parts = [
    trace.mode === "demo" ? "Demo CPU · Fallback" :
      trace.mode === "fallback" ? "Kết quả đã lưu · Fallback" :
      trace.mode === "saved" ? "Kết quả đã lưu" : "Đầu vào",
    trace.stage1_count == null ? "" : count(trace.stage1_count) + " ứng viên",
    trace.rerank_count == null ? "" : count(trace.rerank_count) + " điểm Stage 2 được dùng",
    trace.gate_reason ? "Gate · " + trace.gate_reason : "",
  ].filter(Boolean);
  $("trace-summary").textContent = parts.join(" · ");
  const note = trace.note || (trace.mode === "inspect" ? "Chưa có lần chạy phù hợp. Bạn vẫn có thể xem ảnh và truy vấn." : "");
  $("trace-note").textContent = note;
  $("trace-note").hidden = !note;
  const rankKey = ({
    compare: trace.final_count ? "final" : "stage1",
    stage1: "stage1", rerank: "rerank", final: "final",
  })[state.stage] + "_rank";
  const limit = Number($("rank-limit").value);
  $("query-outcomes").innerHTML = outcomePanel("Stage 1", trace.outcomes.stage1, limit) +
    outcomePanel("Kết quả cuối", trace.outcomes.final, limit);
  renderSource(trace.source);
  const filter = $("rank-filter").value;
  const items = trace.candidates.filter((item) => {
    if (!item[rankKey] || item[rankKey] > limit) return false;
    if (filter === "changed") return item.stage1_rank != null && item.final_rank != null && item.stage1_rank !== item.final_rank;
    return filter === "all" || item.relation === filter;
  }).sort((a, b) => a[rankKey] - b[rankKey]);
  if (!items.length) {
    $("rank-results").innerHTML = empty(trace.candidates.length ? "Không có ảnh khớp bộ lọc trong top đã chọn." : "Chưa có bảng xếp hạng.");
    return;
  }
  if (state.stage === "compare") {
    $("rank-results").innerHTML = comparison(items);
    return;
  }
  const scoreKey = state.stage + "_score";
  $("rank-results").innerHTML = '<div class="rank-grid">' + items.map((item) =>
    '<article class="entry">' + photo(item) + '<div class="entry-body"><strong>#' + item[rankKey] +
    '</strong><span class="mono">' + escape(item.id) + "</span>" + relation(item) +
    (item[scoreKey] == null ? "" : '<span class="muted">Điểm ' + score(item[scoreKey]) + "</span>") + "</div></article>"
  ).join("") + "</div>";
}

async function loadGallery() {
  if (!state.dataset) return;
  const sequence = ++requests.gallery;
  const data = await get("/" + state.dataset + "/gallery", {
    q: $("gallery-search").value,
    offset: state.galleryOffset,
    limit: pageSize.gallery,
  });
  if (sequence !== requests.gallery) return;
  $("gallery-total").textContent = count(data.total) + " ảnh";
  $("gallery-grid").innerHTML = data.items.map((item) =>
    '<article class="entry">' + photo(item) + '<div class="entry-body mono">' +
    escape(item.title) + "</div></article>"
  ).join("") || empty("Không có ảnh khớp nội dung tìm.");
  pageControls("gallery-pages", state.galleryOffset, pageSize.gallery, data.total, (direction) => {
    state.galleryOffset += direction;
    background(loadGallery());
  });
}

function refreshView() {
  return state.view === "gallery" ? loadGallery() : loadQueries(true);
}

function onInput(input, execute) {
  let timer;
  $(input).addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(execute, 180);
  });
}

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    state.view = button.dataset.view;
    press("[data-view]", "view", state.view);
    $("query-view").hidden = state.view !== "queries";
    $("gallery-view").hidden = state.view !== "gallery";
    background(refreshView());
  });
}
for (const button of $("stages").querySelectorAll("button")) {
  button.addEventListener("click", () => {
    state.stage = button.dataset.stage;
    renderRanking();
  });
}
for (const id of ["query-list", "query-details"]) {
  $(id).addEventListener("click", (event) => {
    const button = event.target.closest("button[data-query]");
    if (button) background(openQuery(button.dataset.query));
  });
}
$("run").addEventListener("change", () => {
  state.run = $("run").value;
  state.queryOffset = 0;
  $("coverage-label").hidden = !state.run;
  updateOutcomeFilter();
  background(loadQueries(true));
});
for (const id of ["scenario", "covered", "query-outcome", "rank-limit"]) {
  $(id).addEventListener("change", () => {
    state.queryOffset = 0;
    background(loadQueries(true));
  });
}
onInput("query-search", () => {
  state.queryOffset = 0;
  background(loadQueries());
});
onInput("gallery-search", () => {
  state.galleryOffset = 0;
  background(loadGallery());
});
$("rank-filter").addEventListener("change", renderRanking);
$("workspace").addEventListener("click", (event) => {
  const item = event.target.closest("button[data-photo]");
  if (!item) return;
  $("image-dialog-title").textContent = item.dataset.name;
  $("image-preview").alt = item.dataset.name;
  $("image-preview").src = item.dataset.photo;
  $("image-dialog").showModal();
});
$("image-close").addEventListener("click", () => $("image-dialog").close());

async function init() {
  const catalog = await get("/catalog");
  $("pinpoint-status").textContent = catalog.pinpoint_present
    ? "Có thư mục cục bộ · Chỉ dùng đánh giá cuối"
    : "Chưa có trên máy · Chỉ dùng đánh giá cuối";
  for (const dataset of catalog.datasets) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "dataset-button";
    button.dataset.id = dataset.id;
    button.disabled = !dataset.available;
    button.innerHTML = '<span class="dataset-dot" aria-hidden="true"></span>' + escape(dataset.label);
    button.addEventListener("click", () => background(chooseDataset(dataset)));
    $("datasets").append(button);
  }
  const first = catalog.datasets.find((dataset) => dataset.available);
  if (first) await chooseDataset(first);
  else error("Chưa có dataset trên máy chạy explorer.");
}

background(init());
