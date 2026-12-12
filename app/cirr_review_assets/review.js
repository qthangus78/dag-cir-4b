"use strict";

const byId = (id) => document.getElementById(id);
const PAGE_SIZE = 30;
const counts = new Intl.NumberFormat("vi-VN");
const labelNames = {
  positive: "Dương",
  negative: "Âm",
  hard_negative: "Âm khó",
  uncertain: "Chưa rõ",
};
const reviewLabelPriority = { negative: 1, uncertain: 2, positive: 3 };

let queries = [];
let visible = [];
let page = 0;
let activeId = null;
let activeQuery = null;
let storageKey = "";
let reviews = {};

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function error(message = "") {
  byId("error").textContent = message;
  byId("error").hidden = !message;
}

async function json(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Không tải được dữ liệu CIRR.");
  return data;
}

function reviewState(id) {
  const review = reviews[id];
  if (review?.reviewed) return "done";
  return review ? "started" : "todo";
}

function refreshCounts() {
  const checked = queries.filter(({ id }) => reviews[id]?.reviewed).length;
  byId("review-total").textContent = counts.format(checked);
  byId("export").disabled = !Object.keys(reviews).length;
}

function saveReview(update, message = "Đã lưu trên trình duyệt này.") {
  const review = reviews[activeId] || { reviewed: false, note: "", labels: {} };
  update(review);
  if (review.reviewed || review.note.trim() || Object.keys(review.labels).length) {
    reviews[activeId] = review;
  } else {
    delete reviews[activeId];
  }
  try {
    localStorage.setItem(storageKey, JSON.stringify(reviews));
    byId("save-status").textContent = message;
  } catch {
    byId("save-status").textContent = "Trình duyệt không lưu được. Xuất CSV trước khi đóng trang.";
  }
  refreshCounts();
  filterQueries({ keepOpen: true });
}

function shortId(id) {
  return id.split(":").at(-1);
}

function filterQueries({ keepOpen = false } = {}) {
  const terms = byId("search").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const reviewFilter = byId("review-filter").value;
  const blind = byId("blind").checked;
  const judgeFilter = blind ? "all" : byId("judge-filter").value;
  const positiveFilter = blind ? "all" : byId("positive-filter").value;
  visible = queries.filter((query) => {
    const text = [query.id, query.text, query.target_id].join(" ").toLowerCase();
    if (!terms.every((term) => text.includes(term))) return false;
    if (reviewFilter !== "all" && reviewState(query.id) !== reviewFilter) return false;
    if (positiveFilter === "none" && query.additional_positive_count !== 0) return false;
    if (positiveFilter === "any" && query.additional_positive_count === 0) return false;
    if (judgeFilter === "top-positive") return query.top1_label === "positive";
    if (judgeFilter === "conflict") return query.anchor_conflict;
    if (judgeFilter === "missing") return query.judged_count === 0;
    return true;
  });

  const index = visible.findIndex(({ id }) => id === activeId);
  if (!keepOpen && index === -1) {
    page = 0;
    openQuery(visible[0]?.id ?? null);
    return;
  }
  if (!keepOpen) page = Math.floor(index / PAGE_SIZE);
  renderQueue();
}

function renderQueue() {
  const pages = Math.max(1, Math.ceil(visible.length / PAGE_SIZE));
  page = Math.min(page, pages - 1);
  const list = byId("query-list");
  const scroll = list.scrollTop;
  list.replaceChildren();
  if (!visible.length) list.append(element("p", "empty", "Không có truy vấn phù hợp."));
  for (const query of visible.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE)) {
    const button = element("button", "query-row");
    button.type = "button";
    button.dataset.query = query.id;
    button.setAttribute("aria-current", String(query.id === activeId));
    button.title = query.text;
    const state = reviewState(query.id);
    const status = { done: "Đã rà", started: "Đang rà", todo: "" }[state];
    const meta = element("span", "query-row-meta");
    meta.append(element("span", "query-id", "#" + shortId(query.id)), element("span", "row-state " + state, status));
    button.append(meta, element("span", "query-row-text", query.text));
    button.addEventListener("click", () => openQuery(query.id, true));
    list.append(button);
  }
  list.scrollTop = scroll;
  byId("filter-count").textContent = counts.format(visible.length) + " kết quả";
  byId("page-number").textContent = visible.length ? "Trang " + (page + 1) + " / " + pages : "Trang —";
  byId("previous-page").disabled = page === 0;
  byId("next-page").disabled = page + 1 >= pages;
  const index = visible.findIndex(({ id }) => id === activeId);
  byId("previous-query").disabled = index < 1;
  byId("next-query").disabled = index === -1 ? !visible.length : index + 1 >= visible.length;
}

function changePage(step) {
  page += step;
  byId("query-list").scrollTop = 0;
  renderQueue();
}

function changeQuery(step) {
  const index = visible.findIndex(({ id }) => id === activeId) + step;
  if (!visible[index]) return;
  page = Math.floor(index / PAGE_SIZE);
  openQuery(visible[index].id);
  byId("query-list").querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
}

function imageButton(item, description, lazy = false) {
  const button = element("button", "image-button");
  const image = element("img");
  button.type = "button";
  button.setAttribute("aria-label", "Phóng to " + description + " " + item.id);
  image.src = item.url;
  image.alt = description + " " + item.id;
  image.loading = lazy ? "lazy" : "eager";
  image.decoding = "async";
  image.addEventListener("error", () => {
    image.alt = "Thiếu ảnh " + item.id;
    button.disabled = true;
  });
  button.addEventListener("click", () => {
    byId("lightbox-label").textContent = description + " · " + item.id;
    byId("lightbox-image").src = item.url;
    byId("lightbox-image").alt = image.alt;
    byId("lightbox").showModal();
  });
  button.append(image);
  return button;
}

function anchor(item, title) {
  const figure = element("figure", "anchor");
  const caption = element("figcaption");
  caption.append(element("strong", "", title), element("span", "image-id", item.id));
  figure.append(imageButton(item, title), caption);
  return figure;
}

function setReviewedButton() {
  const done = Boolean(reviews[activeId]?.reviewed);
  const button = byId("reviewed");
  button.setAttribute("aria-pressed", String(done));
  button.textContent = done ? "Đã rà · Bỏ đánh dấu" : "Đánh dấu đã rà";
}

function reviewButtons(candidate) {
  const buttons = element("div", "review-labels");
  buttons.setAttribute("role", "group");
  buttons.setAttribute("aria-label", "Nhãn rà cho " + candidate.id);
  const labels = ["positive", "negative", "uncertain"];
  for (const label of labels) {
    const button = element("button", "button outline", labelNames[label]);
    button.type = "button";
    button.dataset.label = label;
    button.setAttribute("aria-pressed", String(reviews[activeId]?.labels[candidate.pair_id]?.value === label));
    button.addEventListener("click", () => {
      saveReview((review) => {
        if (review.labels[candidate.pair_id]?.value === label) delete review.labels[candidate.pair_id];
        else review.labels[candidate.pair_id] = { candidate: candidate.id, value: label };
      });
      const savedLabel = reviews[activeId]?.labels[candidate.pair_id]?.value;
      for (const option of buttons.children) option.setAttribute("aria-pressed", String(option.dataset.label === savedLabel));
    });
    buttons.append(button);
  }
  return buttons;
}

function renderCandidate(candidate) {
  const label = candidate.proposed_label;
  const card = element("article", "candidate" + (candidate.is_target ? " target" : ""));
  const header = element("div", "candidate-header");
  header.append(element("span", "rank", "#" + candidate.rerank_rank + " · 8B"));
  header.append(element("span", "model-info pill " + (label || "missing"), label ? "Đề xuất · " + labelNames[label] : "Chưa có nhãn"));
  const body = element("div", "candidate-body");
  body.append(element("span", "image-id", candidate.id));
  if (candidate.is_target) body.append(element("span", "pill target-pill", "Ảnh đích chính thức"));
  if (candidate.duplicates.length) {
    const duplicates = element("details", "evidence");
    duplicates.append(element("summary", "", "ID ảnh trùng đã gộp"));
    for (const duplicate of candidate.duplicates) {
      const row = element("p", "image-id", duplicate.id);
      const originalLabel = labelNames[duplicate.source_proposed_label] || "Chưa có nhãn";
      row.append(element("span", "model-info", " · " + originalLabel));
      duplicates.append(row);
    }
    body.append(duplicates);
  }
  const branch = candidate.selection_branch === "reranker" ? "Suất 8B" : "Suất bổ sung S1";
  const scores = "8B " + candidate.rerank_score.toFixed(3) + " · S1 #" + candidate.s1_rank + " / " + candidate.s1_score.toFixed(3);
  body.append(element("span", "score", scores), element("span", "score", branch));
  if (candidate.judge) {
    const { method, batch, probability_fallback, evidence, manual_review } = candidate.judge;
    const details = element("details", "evidence model-info");
    details.append(element("summary", "", "32B " + labelNames[candidate.judge.label] + " · " + method + " · " + batch));
    for (const prior of candidate.judgment_history.slice(0, -1)) {
      const stage = prior.stage === "top8" ? "Lượt đầu (" + prior.method + ")" : prior.method;
      details.append(element("p", "", stage + " · " + labelNames[prior.label]));
    }
    if (manual_review) details.append(element("p", "", "Cần rà thủ công."));
    for (const line of evidence) details.append(element("p", "", line));
    if (probability_fallback) details.append(element("p", "", "Phân xử bằng xác suất token A/B."));
    body.append(details);
  }
  if (candidate.probe_label) body.append(element("span", "score model-info", "Score probe · " + labelNames[candidate.probe_label]));
  body.append(reviewButtons(candidate));
  card.append(header, imageButton(candidate, "Ứng viên hạng " + candidate.rerank_rank, true), body);
  return card;
}

function renderQuery(query) {
  byId("query-id").textContent = query.id;
  byId("query-text").textContent = query.text;
  const references = query.references.map((item, index) => anchor(item, query.references.length > 1 ? "Tham chiếu " + (index + 1) : "Ảnh tham chiếu"));
  byId("anchors").replaceChildren(...references, anchor(query.target, query.target_in_shortlist ? "Ảnh đích chính thức" : "Ảnh đích ngoài shortlist"));
  byId("shortlist-summary").textContent = query.candidates.length + "/" + query.original_candidate_count + " ảnh sau gộp";
  byId("shortlist-judge-summary").textContent = counts.format(query.additional_positive_count) + " dương đề xuất ngoài ảnh đích"
    + " · " + query.judged_count + "/" + query.original_candidate_count + " ID gốc đã có phán quyết 32B"
    + (query.anchor_conflict ? " · 32B chấm ảnh đích âm" : "");
  byId("candidates").replaceChildren(...query.candidates.map(renderCandidate));
  byId("note").value = reviews[query.id]?.note || "";
  byId("save-status").textContent = "Nhãn rà được lưu trong trình duyệt này.";
  setReviewedButton();
  byId("shortlist-panel").hidden = false;
}

async function openQuery(id, restoreFocus = false) {
  if (activeId === id && activeQuery) return;
  activeId = id;
  activeQuery = null;
  error();
  renderQueue();
  if (restoreFocus) byId("query-list").querySelector('[aria-current="true"]')?.focus({ preventScroll: true });
  const url = new URL(location.href);
  if (id) url.searchParams.set("q", shortId(id));
  else url.searchParams.delete("q");
  history.replaceState(null, "", url);
  byId("query-id").textContent = id || "—";
  byId("query-text").textContent = id ? "Đang tải truy vấn…" : "Không có truy vấn để hiển thị";
  byId("anchors").replaceChildren();
  byId("shortlist-panel").hidden = true;
  if (!id) return;
  try {
    const query = await json("/api/cirr-review/queries/" + encodeURIComponent(id));
    if (activeId === id) {
      activeQuery = query;
      renderQuery(query);
    }
  } catch (failure) {
    if (activeId === id) {
      byId("query-text").textContent = "Không tải được truy vấn";
      error(failure.message);
    }
  }
}

function csvCell(value) {
  const text = String(value);
  const safe = /^[\s]*[=+@-]|^[\t\r\n]/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

function exportReviews() {
  const records = [["query_id", "candidate_id", "pair_id", "review_label", "query_reviewed", "query_note"]];
  for (const { id } of queries) {
    const review = reviews[id];
    if (!review) continue;
    const entries = Object.entries(review.labels);
    if (!entries.length) records.push([id, "", "", "", review.reviewed, review.note]);
    for (const [pairId, label] of entries) {
      records.push([id, label.candidate, pairId, label.value, review.reviewed, review.note]);
    }
  }
  const content = records.map((row) => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", content], { type: "text/csv;charset=utf-8" }));
  const link = element("a");
  link.href = url;
  link.download = "cirr-review.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function mergeSavedLabels() {
  for (const { id, review_aliases } of queries) {
    const labels = reviews[id]?.labels;
    if (!labels) continue;
    for (const [pairId, alias] of Object.entries(review_aliases)) {
      const removed = labels[pairId];
      if (!removed) continue;
      const kept = labels[alias.pair_id];
      if (!kept || reviewLabelPriority[removed.value] > reviewLabelPriority[kept.value]) {
        labels[alias.pair_id] = { candidate: alias.candidate_id, value: removed.value };
      }
      delete labels[pairId];
    }
  }
}

async function start() {
  const params = new URL(location.href).searchParams;
  const requested = params.get("q");
  const positiveFilter = params.get("positive");
  try {
    const data = await json("/api/cirr-review/queries");
    queries = data.queries;
    storageKey = "cirr-review:" + data.cohort;
    try {
      reviews = JSON.parse(localStorage.getItem(storageKey)) || {};
    } catch {
      reviews = {};
    }
    mergeSavedLabels();
    byId("total").textContent = counts.format(queries.length);
    byId("judge-total").textContent = counts.format(queries.filter((query) => query.judged_count > 0).length);
    refreshCounts();
    if (positiveFilter === "none" || positiveFilter === "any") {
      byId("positive-filter").value = positiveFilter;
    }
    filterQueries({ keepOpen: true });
    const index = Math.max(0, visible.findIndex(({ id }) => id === requested || shortId(id) === requested));
    page = Math.floor(index / PAGE_SIZE);
    openQuery(visible[index]?.id ?? null);
  } catch (failure) {
    error(failure.message);
    byId("query-list").replaceChildren(element("p", "empty", "Không tải được danh sách."));
  }
}

byId("search").addEventListener("input", () => filterQueries());
byId("review-filter").addEventListener("change", () => filterQueries());
byId("judge-filter").addEventListener("change", () => filterQueries());
byId("positive-filter").addEventListener("change", ({ target }) => {
  const url = new URL(location.href);
  if (target.value === "all") url.searchParams.delete("positive");
  else url.searchParams.set("positive", target.value);
  history.replaceState(null, "", url);
  filterQueries();
});
byId("previous-page").addEventListener("click", () => changePage(-1));
byId("next-page").addEventListener("click", () => changePage(1));
byId("previous-query").addEventListener("click", () => changeQuery(-1));
byId("next-query").addEventListener("click", () => changeQuery(1));
byId("blind").addEventListener("change", ({ target }) => {
  document.body.classList.toggle("blind", target.checked);
  filterQueries({ keepOpen: true });
});
byId("reviewed").addEventListener("click", () => {
  saveReview((review) => { review.reviewed = !review.reviewed; });
  setReviewedButton();
});
byId("note").addEventListener("input", ({ target }) => {
  saveReview((review) => { review.note = target.value; });
});
byId("export").addEventListener("click", exportReviews);
start();
