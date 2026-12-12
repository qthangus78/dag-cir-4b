"""ComposeSearch Studio — Interactive Multi-Image & Iterative CIR Web MVP (+20% Bonus).

Launch locally:
    uvicorn app.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_demo_check import generate_demo_dataset
from src.data.pinpoint_dataset import PinPointEvalDataset
from src.data.schemas import CIRQuery
from src.pipeline.cir_pipeline import AutonomousCIRPipeline
from app.cirr_review import router as cirr_review_router
from app.explorer import router as explorer_router

app = FastAPI(
    title="ComposeSearch Studio — DAG-CIR-4B",
    description="CS419 Bonus (+20%) Interactive Multi-Image Composed Retrieval MVP",
    version="1.0.0",
)
app.include_router(explorer_router)
app.include_router(cirr_review_router)
app.mount("/explorer-assets", StaticFiles(directory=ROOT / "app" / "explorer_assets"))
app.mount("/cirr-review-assets", StaticFiles(directory=ROOT / "app" / "cirr_review_assets"))

_STATE: dict[str, Any] = {}
_ENGINE_LOCK = Lock()


@lru_cache(maxsize=1)
def _get_demo_dataset() -> PinPointEvalDataset:
    demo_dir = ROOT / "data" / "demo_benchmark"
    if not (demo_dir / "corpus.json").exists():
        generate_demo_dataset(demo_dir)
    return PinPointEvalDataset(demo_dir, for_training=False)


def _get_engine() -> tuple[AutonomousCIRPipeline, PinPointEvalDataset]:
    with _ENGINE_LOCK:
        ds = _get_demo_dataset()
        if "pipeline" not in _STATE:
            pipeline = AutonomousCIRPipeline(ROOT / "configs" / "default_4b_pipeline.yaml")
            pipeline.build_gallery_index(ds.corpus)
            _STATE["pipeline"] = pipeline
        return _STATE["pipeline"], ds


def _model_status(pipeline: AutonomousCIRPipeline | None) -> dict[str, Any]:
    if pipeline is None:
        return {"audit": None, "model_mode": None, "indexing_stats": {}}
    return {
        "audit": pipeline.auditor.to_dict(),
        "model_mode": {
            "fallback_mode": bool(pipeline.fallback_components),
            "fallback_components": list(pipeline.fallback_components),
        },
        "indexing_stats": pipeline.index.indexing_stats,
    }


class SearchRequest(BaseModel):
    reference_ids: list[str] = Field(default_factory=list)
    uploaded_data_urls: list[str] = Field(default_factory=list)
    modification_text: str
    top_k: int = Field(default=8, ge=1, le=50)


@app.get("/api/gallery")
def api_gallery(include_model: bool = True) -> dict[str, Any]:
    pipeline, ds = _get_engine() if include_model else (_STATE.get("pipeline"), _get_demo_dataset())
    items = [
        {
            "image_id": c.image_id,
            "title": c.metadata.get("title", c.image_id),
            "category": c.metadata.get("category", "Gallery"),
            "image_url": f"/api/image/{c.image_id}",
        }
        for c in ds.corpus
    ]
    return {
        "gallery": items,
        **_model_status(pipeline),
    }


@app.get("/api/image/{image_id}")
def api_image(image_id: str) -> FileResponse:
    item = next((item for item in _get_demo_dataset().corpus if item.image_id == image_id), None)
    if item is None or not Path(item.image_path).is_file():
        raise HTTPException(status_code=404, detail=f"Image '{image_id}' not found.")
    return FileResponse(item.image_path)


@app.post("/api/search")
def api_search(req: SearchRequest) -> dict[str, Any]:
    if not req.reference_ids and not req.uploaded_data_urls:
        raise HTTPException(
            status_code=400, detail="Select or upload at least one reference image."
        )
    pipeline, ds = _get_engine()

    ref_ids: list[str] = []
    ref_paths: list[str] = []
    temp_files: list[Path] = []

    try:
        for rid in req.reference_ids:
            p = pipeline.index.image_paths.get(rid)
            if not p:
                raise HTTPException(status_code=404, detail=f"Unknown reference_id '{rid}'")
            ref_ids.append(rid)
            ref_paths.append(p)

        for idx, data_url in enumerate(req.uploaded_data_urls):
            encoded = data_url.split(",", 1)[-1]
            raw_bytes = base64.b64decode(encoded)
            im = Image.open(BytesIO(raw_bytes)).convert("RGB")
            tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            tmp.close()
            tmp_path = Path(tmp.name)
            im.save(tmp_path)
            temp_files.append(tmp_path)
            ref_ids.append(f"uploaded_ref_{idx}")
            ref_paths.append(str(tmp_path))

        norm_info = pipeline.normalizer.normalize(req.modification_text)
        query = CIRQuery(
            query_id="live_studio_query",
            reference_ids=ref_ids,
            reference_paths=ref_paths,
            modification_text=req.modification_text,
        )
        pred = pipeline.retrieve_one(query, top_k=req.top_k)

        title_map = {c.image_id: c.metadata.get("title", c.image_id) for c in ds.corpus}
        results = [
            {
                "rank": i + 1,
                "image_id": cand.image_id,
                "title": title_map.get(cand.image_id, cand.image_id),
                "image_url": f"/api/image/{cand.image_id}",
                "final_score": cand.final_score,
                "stage1_score": cand.stage1_score,
                "rerank_score": cand.rerank_score,
                "clone_penalty": cand.clone_penalty,
            }
            for i, cand in enumerate(pred.candidates)
        ]

        return {
            "query_diagnostics": {
                "raw_text": norm_info.raw_text,
                "canonical_text": norm_info.canonical_text,
                "is_multi_image": query.is_multi_image,
                "has_negation": norm_info.has_negation,
                "is_swap_or_remove": norm_info.is_swap_or_remove,
                "reranked_candidates": pred.reranked_count,
                "latency_ms": pred.latency_ms,
            },
            "results": results,
            **_model_status(pipeline),
        }
    finally:
        for tf in temp_files:
            tf.unlink(missing_ok=True)


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ComposeSearch Studio — DAG-CIR-4B</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131b33;
      --border: #26335d;
      --accent: #6366f1;
      --accent2: #22d3ee;
      --text: #eef2ff;
      --muted: #94a3b8;
      --ok: #10b981;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, system-ui, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 24px; line-height: 1.5; }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 22px; flex-wrap: wrap; gap: 12px; }
    .badge { background: rgba(16,185,129,0.15); border: 1px solid var(--ok); color: #6ee7b7; padding: 6px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; }
    .grid { display: grid; grid-template-columns: 380px 1fr; gap: 22px; }
    @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
    .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
    h2 { font-size: 16px; margin-bottom: 12px; color: #c7d2fe; }
    .gallery-pick { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; max-height: 280px; overflow-y: auto; margin-bottom: 14px; }
    .thumb { border: 2px solid transparent; border-radius: 10px; overflow: hidden; cursor: pointer; background: #0f172a; transition: 0.15s; position: relative; }
    .thumb.selected { border-color: var(--accent2); box-shadow: 0 0 0 2px rgba(34,211,238,0.3); }
    .thumb img { width: 100%; aspect-ratio: 1; object-fit: cover; display: block; }
    .thumb span { display: block; font-size: 10px; padding: 3px 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--muted); }
    textarea { width: 100%; background: #0b1020; border: 1px solid var(--border); color: var(--text); border-radius: 10px; padding: 10px 12px; min-height: 76px; margin-bottom: 10px; font-size: 14px; }
    .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }
    .preset-btn { background: #1e293b; border: 1px solid var(--border); color: #cbd5e1; font-size: 11px; padding: 5px 9px; border-radius: 8px; cursor: pointer; }
    .preset-btn:hover { border-color: var(--accent2); color: white; }
    .btn { width: 100%; background: linear-gradient(135deg, var(--accent), #0ea5e9); border: none; color: white; font-weight: 700; padding: 12px; border-radius: 10px; cursor: pointer; font-size: 14px; }
    button:disabled { opacity: .55; cursor: default; }
    .diag-bar { display: flex; flex-wrap: wrap; gap: 10px; background: #0f172a; border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; font-size: 12px; color: #cbd5e1; }
    .results-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(195px, 1fr)); gap: 14px; }
    .res-card { background: #0f172a; border: 1px solid var(--border); border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }
    .res-card img { width: 100%; aspect-ratio: 1; object-fit: cover; }
    .res-body { padding: 10px; font-size: 12px; flex: 1; display: flex; flex-direction: column; gap: 5px; }
    .bar-bg { height: 5px; background: #1e293b; border-radius: 99px; overflow: hidden; }
    .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent2)); }
    .iter-btn { margin-top: auto; background: #1e293b; color: #93c5fd; border: 1px solid #334155; border-radius: 7px; padding: 5px; font-size: 11px; cursor: pointer; }
    .iter-btn:hover { background: #334155; color: white; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1 style="font-size:22px;">ComposeSearch Studio <span style="color:var(--accent2);font-size:15px;">DAG-CIR-4B</span></h1>
      <p style="color:var(--muted);font-size:13px;">Multi-Image Composed Retrieval &amp; Iterative Refinement MVP (CS419 Bonus +20%)</p>
    </div>
    <div><a href="/explorer" style="color:#67e8f9;margin-right:12px;">Dataset Explorer</a><span id="auditBadge" class="badge">Loading gallery…</span></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. Select 1 or Multiple Reference Images</h2>
      <div id="galleryPick" class="gallery-pick"></div>
      <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:8px;">
        Or upload custom reference image(s): <input id="fileInput" type="file" accept="image/*" multiple style="margin-top:4px;" />
      </label>

      <h2 style="margin-top:14px;">2. Modification Text Query</h2>
      <textarea id="modText" placeholder="e.g., Add black vertical stripes">Can you put black vertical stripes on this?</textarea>
      <div class="presets">
        <button class="preset-btn" onclick="applyPreset(['img_white_plain'], 'Can you put black vertical stripes on this?')">Pillow + Vertical Stripes</button>
        <button class="preset-btn" onclick="applyPreset(['img_blue_hwhite'], 'Find me this blue item without stripes, make it solid plain blue')">Negation: Remove Stripes</button>
        <button class="preset-btn" onclick="applyPreset(['img_red_plain','img_white_vblack_1'], 'Combine the red color with white vertical stripes')">Multi-Image Fusion (2 Refs)</button>
      </div>
      <button id="retrieveBtn" class="btn" onclick="runSearch()" disabled>Retrieve Ranked Candidates</button>
    </div>

    <div class="card">
      <h2>Ranked Candidates &amp; Stage-1 / Stage-2 Diagnostics</h2>
      <div id="diagBar" class="diag-bar" role="status">Loading demo images…</div>
      <div id="resultsGrid" class="results-grid"></div>
    </div>
  </div>

  <script>
    let selectedIds = new Set(['img_white_plain']);
    let uploadedUrls = [];
    let galleryReady = false;
    let searching = false;

    document.getElementById('fileInput').addEventListener('change', async (e) => {
      uploadedUrls = [];
      for (const file of e.target.files) {
        const url = await new Promise((res) => {
          const r = new FileReader();
          r.onload = () => res(r.result);
          r.readAsDataURL(file);
        });
        uploadedUrls.push(url);
      }
    });

    // Escape any server/user-provided text before it goes into innerHTML.
    function esc(v) {
      return String(v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }

    function renderAudit(data) {
      const badge = document.getElementById('auditBadge');
      if (!data.model_mode) {
        badge.textContent = 'Model loads on first search';
        return;
      }
      const a = data.audit;
      badge.textContent = data.model_mode.fallback_mode
        ? 'Fallback mode · Demo only'
        : 'Open-Weight: ' + a.total_billions + 'B / 4.0B (' + a.utilization_pct + '%)';
    }

    function updateButtons() {
      document.getElementById('retrieveBtn').disabled = !galleryReady || searching;
      document.querySelectorAll('.preset-btn').forEach(button => {
        button.disabled = !galleryReady || searching;
      });
    }

    async function init() {
      updateButtons();
      try {
        const res = await fetch('/api/gallery?include_model=false');
        if (!res.ok) throw new Error('Gallery request failed (' + res.status + ').');
        const data = await res.json();
        renderAudit(data);
        renderGallery(data.gallery);
        galleryReady = true;
        document.getElementById('diagBar').textContent = 'Choose reference images and click Retrieve. The first search loads the models.';
      } catch (error) {
        document.getElementById('auditBadge').textContent = 'Gallery unavailable';
        document.getElementById('diagBar').textContent = error.message + ' Refresh the page to try again.';
      } finally {
        updateButtons();
      }
    }

    function renderGallery(gallery) {
      const box = document.getElementById('galleryPick');
      box.innerHTML = '';
      for (const item of gallery) {
        const div = document.createElement('div');
        div.className = 'thumb' + (selectedIds.has(item.image_id) ? ' selected' : '');
        div.dataset.id = item.image_id;
        div.innerHTML = `<img src="${esc(item.image_url)}" /><span>${esc(item.title)}</span>`;
        div.onclick = () => {
          if (selectedIds.has(item.image_id)) selectedIds.delete(item.image_id);
          else selectedIds.add(item.image_id);
          renderSelection();
        };
        box.appendChild(div);
      }
    }

    function renderSelection() {
      document.querySelectorAll('.thumb').forEach(el => {
        el.classList.toggle('selected', selectedIds.has(el.dataset.id));
      });
    }

    function applyPreset(ids, text) {
      selectedIds = new Set(ids);
      uploadedUrls = [];
      document.getElementById('fileInput').value = '';
      document.getElementById('modText').value = text;
      renderSelection();
      runSearch();
    }

    function useAsReference(id) {
      selectedIds = new Set([id]);
      renderSelection();
      document.getElementById('modText').focus();
    }

    async function runSearch() {
      if (!galleryReady || searching) return;
      const diagnostics = document.getElementById('diagBar');
      if (!selectedIds.size && !uploadedUrls.length) {
        diagnostics.textContent = 'Select or upload at least one reference image.';
        return;
      }
      searching = true;
      updateButtons();
      diagnostics.textContent = 'Searching gallery… The first search also loads model weights.';
      try {
        const res = await fetch('/api/search', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            reference_ids: Array.from(selectedIds),
            uploaded_data_urls: uploadedUrls,
            modification_text: document.getElementById('modText').value,
            top_k: 8
          })
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(typeof data.detail === 'string' ? data.detail : 'Search failed (' + res.status + ').');
        }
        renderAudit(data);
        renderResults(data);
      } catch (error) {
        diagnostics.textContent = error.message;
      } finally {
        searching = false;
        updateButtons();
      }
    }

    function renderResults(data) {
      const d = data.query_diagnostics;
      document.getElementById('diagBar').innerHTML =
        `<span><b>Canonical:</b> "${esc(d.canonical_text)}"</span>` +
        `<span><b>Multi-Image:</b> ${d.is_multi_image ? 'YES' : 'No'}</span>` +
        `<span><b>Negation/Swap:</b> ${d.is_swap_or_remove ? 'YES' : 'No'}</span>` +
        `<span><b>Stage-2 Reranked:</b> Top-${d.reranked_candidates}</span>` +
        `<span><b>Latency:</b> ${d.latency_ms} ms</span>`;

      const grid = document.getElementById('resultsGrid');
      grid.innerHTML = '';
      for (const r of data.results) {
        const pct = Math.max(5, Math.min(100, Math.round(r.final_score * 100)));
        const card = document.createElement('div');
        card.className = 'res-card';
        card.innerHTML = `
          <img src="${esc(r.image_url)}" />
          <div class="res-body">
            <div style="font-weight:700;color:#e0e7ff;">#${r.rank} ${esc(r.title)}</div>
            <div class="bar-bg"><div class="bar-fill" style="width:${pct}%"></div></div>
            <div style="color:var(--muted);font-size:11px;">
              Final: <b>${r.final_score.toFixed(3)}</b> | S1: ${r.stage1_score.toFixed(3)} | P(yes): ${r.rerank_score !== null ? r.rerank_score.toFixed(3) : '—'}
            </div>
            <button class="iter-btn" data-id="${esc(r.image_id)}" onclick="useAsReference(this.dataset.id)">Use as Next Reference &rarr;</button>
          </div>`;
        grid.appendChild(card);
      }
    }

    init();
  </script>
</body>
</html>"""
